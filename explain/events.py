"""Read canonical reading events and reconstruct individual map contributions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import OUT_SIZE
from preprocessing.adapters.adhd import iter_observations as iter_adhd
from preprocessing.adapters.dyslexia import iter_observations as iter_dyslexia
from preprocessing.event_features import add_gaussian, inside, map_point, parse_line, _line_mask
from preprocessing.representation_reading import build_representation


@dataclass
class MapEvent:
    """Describe one fixation or existing transition and its exact map mask."""

    channel: int
    index: int
    observation_id: str
    packed_index: int
    mask: np.ndarray | None
    duration_ms: float | None = None
    length: float | None = None
    relation: str | None = None


def raw_observations(dataset: str, source: Path, width: float | None = None,
                     height: float | None = None, *, require_complete: bool = True) -> dict[tuple[int, str], dict]:
    """Load dataset-specific raw events keyed by participant and recording."""
    if dataset == "adhd":
        observations = iter_adhd(source, width or 1024., height or 768.)
    elif dataset == "dyslexia":
        observations = iter_dyslexia(source, width or 1680., height or 1050., require_complete=require_complete)
    else:
        raise ValueError("Event removal is restricted to ADHD and Dyslexia")
    result = {}
    for item in observations:
        key = (int(item["subject_id"]), str(item["observation_id"]))
        if key in result:
            raise ValueError(f"Duplicate raw recording: {key}")
        result[key] = item
    return result


def extract_events(observation: dict, packed_index: int, with_masks: bool = True) -> dict[int, list[MapEvent]]:
    """Extract only measurement-valid events, preserving invalid-row gaps."""
    fix = observation["fixations"]
    bounds = observation["bounds"]
    values = fix[["x", "y", "duration_ms", "start_ms", "end_ms"]].to_numpy(float)
    valid = np.isfinite(values).all(axis=1) & (values[:, 2] >= 0) & (values[:, 4] >= values[:, 3])
    valid &= np.array([inside(x, y, bounds) for x, y in values[:, :2]], dtype=bool)
    lines = [parse_line(value) if bool(aoi) else None
             for value, aoi in zip(fix["line"], fix["valid_aoi"], strict=True)]
    result: dict[int, list[MapEvent]] = {0: [], 1: [], 2: []}
    observation_id = str(observation["observation_id"])
    for i in np.flatnonzero(valid):
        mask = np.zeros((OUT_SIZE, OUT_SIZE), np.float32) if with_masks else None
        if mask is not None:
            add_gaussian(mask, map_point(values[i, 0], values[i, 1], bounds), float(np.log1p(values[i, 2])))
        result[0].append(MapEvent(0, int(i), observation_id, packed_index, mask,
                                  duration_ms=float(values[i, 2])))
    for i in range(len(values) - 1):
        if not valid[i] or not valid[i + 1]:
            continue
        dx = values[i + 1, 0] - values[i, 0]
        if dx == 0:
            continue
        channel = 1 if dx > 0 else 2
        relation = ("unknown" if lines[i] is None or lines[i + 1] is None else
                    "same" if lines[i] == lines[i + 1] else "cross")
        mask = (_line_mask(map_point(*values[i, :2], bounds), map_point(*values[i + 1, :2], bounds))
                if with_masks else None)
        length = float(np.linalg.norm(values[i + 1, :2] - values[i, :2]) / bounds.diagonal)
        result[channel].append(MapEvent(channel, i, observation_id, packed_index, mask,
                                        length=length, relation=relation))
    return result


def check_reconstruction(observation: dict, events: dict[int, list[MapEvent]],
                         saved_image: np.ndarray) -> None:
    """Require exact raw-map and event-mask reconstruction before perturbation."""
    mode = f"{observation['dataset']}_all_valid_horizontal_c3"
    built, _, _ = build_representation(observation["fixations"], observation["saccades"],
                                       observation["bounds"], mode=mode)
    if not np.array_equal(built, saved_image):
        raise ValueError(f"Raw map reconstruction differs: {observation['subject_id']}, {observation['observation_id']}")
    for channel in range(3):
        reconstructed = np.zeros_like(saved_image[channel])
        for event in events[channel]:
            reconstructed += event.mask
        if not np.array_equal(reconstructed, saved_image[channel]):
            raise ValueError(f"Event masks differ in map{channel + 1}: {observation['subject_id']}, {observation['observation_id']}")


def event_pools(events: list[MapEvent], condition: str, threshold: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Return target and reciprocal control indices for a manuscript condition."""
    if condition in {"short_fixation", "long_fixation"}:
        values = np.array([e.duration_ms for e in events], float)
        eligible = np.ones(len(events), bool)
        long = condition.startswith("long")
    elif condition.startswith(("same_line_", "cross_line_")) and "short" not in condition and "long" not in condition:
        same = np.array([e.relation == "same" for e in events], bool)
        cross = np.array([e.relation == "cross" for e in events], bool)
        return (np.flatnonzero(same), np.flatnonzero(cross)) if condition.startswith("same") else (np.flatnonzero(cross), np.flatnonzero(same))
    else:
        values = np.array([e.length for e in events], float)
        eligible = np.array([e.relation == "same" for e in events], bool)
        long = "long" in condition
    if threshold is None or not np.isfinite(threshold):
        return np.array([], int), np.array([], int)
    target = eligible & ((values > threshold) if long else (values <= threshold))
    control = eligible & ((values <= threshold) if long else (values > threshold))
    return np.flatnonzero(target), np.flatnonzero(control)


CONDITIONS = {
    0: ("short_fixation", "long_fixation"),
    1: ("same_line_short_right", "same_line_long_right"),
    2: ("same_line_short_left", "same_line_long_left", "same_line_left", "cross_line_left"),
}
