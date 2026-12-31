"""Shared map geometry and reading-event scalar features."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from . import GAUSSIAN_SIGMA, GAUSSIAN_TRUNCATE, OUT_SIZE, SCALAR_FEATURES


@dataclass(frozen=True)
class Bounds:
    """Store valid screen-coordinate limits."""
    left: float
    top: float
    right: float
    bottom: float

    @property
    def diagonal(self) -> float:
        """Return the diagonal length of the coordinate bounds."""
        return float(np.hypot(self.right - self.left, self.bottom - self.top))


def parse_line(value: object) -> int | None:
    """Extract a numeric line identifier, returning None for missing or unparseable labels."""
    if value is None or pd.isna(value):
        return None
    match = re.search(r"(\d+)", str(value))
    return int(match.group(1)) if match else None


def classify_transition(
    x0: float, line0: int | None, x1: float, line1: int | None
) -> str | None:
    """Classify progression or regression from line order and within-line horizontal position."""
    if line0 is None or line1 is None:
        return None
    if line1 > line0:
        return "progression"
    if line1 < line0:
        return "regression"
    return "progression" if x1 >= x0 else "regression"


def inside(x: float, y: float, bounds: Bounds) -> bool:
    """Check whether a point lies within the inclusive coordinate bounds."""
    return bounds.left <= x <= bounds.right and bounds.top <= y <= bounds.bottom


def map_point(x: float, y: float, bounds: Bounds) -> tuple[int, int]:
    """Scale a screen coordinate to a clipped integer pixel in the output map."""
    px = int(round((x - bounds.left) / (bounds.right - bounds.left) * (OUT_SIZE - 1)))
    py = int(round((y - bounds.top) / (bounds.bottom - bounds.top) * (OUT_SIZE - 1)))
    return int(np.clip(px, 0, OUT_SIZE - 1)), int(np.clip(py, 0, OUT_SIZE - 1))


def add_gaussian(
    channel: np.ndarray,
    center: tuple[int, int],
    value: float,
    sigma: float = GAUSSIAN_SIGMA,
) -> None:
    """Add a truncated Gaussian of the supplied intensity to the channel in place."""
    radius = int(np.ceil(GAUSSIAN_TRUNCATE * sigma))
    cx, cy = center
    x0, x1 = max(0, cx - radius), min(channel.shape[1], cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(channel.shape[0], cy + radius + 1)
    xs = np.arange(x0, x1, dtype=np.float32) - cx
    ys = np.arange(y0, y1, dtype=np.float32) - cy
    kernel = np.exp(-(ys[:, None] ** 2 + xs[None, :] ** 2) / (2 * sigma**2))
    channel[y0:y1, x0:x1] += kernel.astype(np.float32) * np.float32(value)


def _line_mask(p0: tuple[int, int], p1: tuple[int, int]) -> np.ndarray:
    """Return a one-pixel-wide binary line mask between two output-map pixels."""
    mask = np.zeros((OUT_SIZE, OUT_SIZE), dtype=np.float32)
    cv2.line(mask, p0, p1, 1.0, thickness=1, lineType=cv2.LINE_8)
    return mask


def _values(frame: pd.DataFrame, column: str) -> np.ndarray:
    """Convert a frame column to float64, coercing nonnumeric values to NaN."""
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)


def _safe_mean(values: np.ndarray | list[float]) -> float:
    """Return the arithmetic mean, or zero when no values are present."""
    return float(np.mean(values)) if len(values) else 0.0


def _safe_std(values: np.ndarray | list[float]) -> float:
    """Return the population standard deviation, or zero for an empty input."""
    return float(np.std(values)) if len(values) else 0.0


def build_representation(
    fixations: pd.DataFrame,
    saccades: pd.DataFrame,
    bounds: Bounds,
) -> tuple[np.ndarray, dict[str, float], dict[str, int | float]]:
    """Build the base reading representation, scalar features and event-quality counts from canonical event tables."""
    x, y = _values(fixations, "x"), _values(fixations, "y")
    duration = _values(fixations, "duration_ms")
    start, end = _values(fixations, "start_ms"), _values(fixations, "end_ms")
    aoi_valid = fixations["valid_aoi"].fillna(False).astype(bool).to_numpy()
    valid = (
        np.isfinite(x) & np.isfinite(y) & np.isfinite(duration)
        & np.isfinite(start) & np.isfinite(end) & (duration >= 0) & aoi_valid
        & np.asarray([inside(a, b, bounds) for a, b in zip(x, y)], dtype=bool)
    )
    lines = [parse_line(value) for value in fixations["line"]]

    channels = np.zeros((3, OUT_SIZE, OUT_SIZE), dtype=np.float32)
    for index in np.flatnonzero(valid):
        add_gaussian(
            channels[0], map_point(x[index], y[index], bounds),
            float(np.log1p(duration[index])),
        )

    progression = regression = unclassified = considered = 0
    progression_amplitudes: list[float] = []
    regression_amplitudes: list[float] = []
    diagonal = max(bounds.diagonal, 1e-8)
    for index in range(len(fixations) - 1):
        if not (valid[index] and valid[index + 1]):
            continue
        if x[index] == x[index + 1] and y[index] == y[index + 1]:
            continue
        considered += 1
        kind = classify_transition(x[index], lines[index], x[index + 1], lines[index + 1])
        if kind is None:
            unclassified += 1
            continue
        amplitude = float(np.hypot(x[index + 1] - x[index], y[index + 1] - y[index]) / diagonal)
        mask = _line_mask(
            map_point(x[index], y[index], bounds),
            map_point(x[index + 1], y[index + 1], bounds),
        )
        if kind == "progression":
            channels[1] += mask
            progression += 1
            progression_amplitudes.append(amplitude)
        else:
            channels[2] += mask
            regression += 1
            regression_amplitudes.append(amplitude)

    sx, sy = _values(saccades, "start_x"), _values(saccades, "start_y")
    ex, ey = _values(saccades, "end_x"), _values(saccades, "end_y")
    sd = _values(saccades, "duration_ms")
    saccade_aoi_valid = (
        saccades["valid_aoi"].fillna(False).astype(bool).to_numpy()
        if "valid_aoi" in saccades
        else np.ones(len(saccades), dtype=bool)
    )
    saccade_valid = (
        np.isfinite(sx) & np.isfinite(sy) & np.isfinite(ex) & np.isfinite(ey)
        & np.isfinite(sd) & (sd >= 0) & saccade_aoi_valid
        & np.asarray([inside(a, b, bounds) for a, b in zip(sx, sy)], dtype=bool)
        & np.asarray([inside(a, b, bounds) for a, b in zip(ex, ey)], dtype=bool)
    )
    saccade_duration = sd[saccade_valid]
    saccade_amplitude = np.hypot(ex[saccade_valid] - sx[saccade_valid], ey[saccade_valid] - sy[saccade_valid]) / diagonal
    kept = np.flatnonzero(valid)
    kept_duration = duration[kept]
    recording_duration = max(0.0, float(end[kept[-1]] - start[kept[0]])) if kept.size else 0.0
    classified = progression + regression
    scalars = {
        "log1p_recording_duration_ms": float(np.log1p(recording_duration)),
        "log1p_fixation_count": float(np.log1p(kept.size)),
        "log1p_total_fixation_duration_ms": float(np.log1p(kept_duration.sum())),
        "mean_fixation_duration_ms": _safe_mean(kept_duration),
        "std_fixation_duration_ms": _safe_std(kept_duration),
        "mean_saccade_duration_ms": _safe_mean(saccade_duration),
        "std_saccade_duration_ms": _safe_std(saccade_duration),
        "mean_saccade_amplitude_roi": _safe_mean(saccade_amplitude),
        "std_saccade_amplitude_roi": _safe_std(saccade_amplitude),
        "regression_fraction": float(regression / classified) if classified else 0.0,
        "mean_progression_amplitude_roi": _safe_mean(progression_amplitudes),
        "mean_regression_amplitude_roi": _safe_mean(regression_amplitudes),
    }
    if tuple(scalars) != SCALAR_FEATURES or not np.isfinite(list(scalars.values())).all():
        raise ValueError("Invalid scalar representation")
    qc = {
        "fixation_total": len(fixations),
        "fixation_kept": int(kept.size),
        "fixation_rejected": int(len(fixations) - kept.size),
        "transitions_considered": considered,
        "progression_transitions": progression,
        "regression_transitions": regression,
        "unclassified_transitions": unclassified,
        "saccades_total": len(saccades),
        "saccades_kept": int(saccade_valid.sum()),
        "empty_fixations": int(kept.size == 0),
        "empty_saccades": int(not saccade_valid.any()),
    }
    return channels, scalars, qc


def tensor_sha256(image: np.ndarray) -> str:
    """Return the SHA256 digest of the contiguous tensor bytes."""
    digest = hashlib.sha256()
    digest.update(str(image.dtype).encode())
    digest.update(np.asarray(image.shape, dtype=np.int64).tobytes())
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()

