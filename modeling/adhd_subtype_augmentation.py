"""Event-consistent ADHD coordinate augmentation for subtype training."""

from __future__ import annotations
import hashlib
from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd
import torch
from . import SCALAR_FEATURES
from preprocessing.adapters.adhd import iter_observations
from .data import SubjectDataset, normalize_image
from preprocessing.representation_reading import build_representation


def material_regions(directory):
    """Estimate text-line bounds and record stimulus filenames and hashes.

    Bounds are inferred from image pixels; they are not word-level AOIs.
    """
    regions = {}
    files = []
    for path in sorted(Path(directory).glob("*.png")):
        m = re.fullmatch(r"emrlab_i(\d+)t\d+p(\d+)l01", path.stem)
        if not m:
            continue
        key = tuple(map(int, m.groups()))
        if key in regions:
            raise ValueError(f"Ambiguous stimulus: {key}")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (768, 1024):
            raise ValueError(f"Expected 1024x768 material: {path}")
        # Group ink rows into candidate text lines.
        ink = image < 180
        counts = ink.sum(axis=1)
        active = np.flatnonzero(counts >= max(8, counts.max() * 0.12))
        bands = []
        for y in active:
            if not bands or y - bands[-1][-1] > 4:
                bands.append([int(y)])
            else:
                bands[-1].append(int(y))
        bands = [b for b in bands if b[-1] - b[0] + 1 >= 6]
        if not bands:
            raise ValueError(f"Cannot identify text lines: {path}")
        scores = [int(ink[b[0] : b[-1] + 1].sum()) for b in bands]
        bands = [b for b, score in zip(bands, scores) if score >= max(scores) * 0.15]
        # Keep up to four strongest lines in top-to-bottom order.
        bands = sorted(
            sorted(bands, key=lambda b: int(ink[b[0] : b[-1] + 1].sum()), reverse=True)[:4],
            key=lambda b: b[0],
        )
        boxes = {}
        for line, band in enumerate(bands, 1):
            y0, y1 = band[0], band[-1]
            xs = np.flatnonzero(ink[y0 : y1 + 1].any(axis=0))
            boxes[line] = (float(xs.min()), float(y0), float(xs.max()), float(y1))
        regions[key] = boxes
        files.append(
            dict(
                path=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                content=key[0],
                page=key[1],
                line_boxes=boxes,
            )
        )
    if not regions:
        raise ValueError("No supported material PNGs found")
    return regions, files


def measurement_valid(fix, bounds):
    """Mark fixations with finite timing and coordinates inside the screen."""
    v = fix[["x", "y", "duration_ms", "start_ms", "end_ms"]].to_numpy(float)
    return (
        np.isfinite(v).all(axis=1)
        & (v[:, 2] >= 0)
        & (v[:, 4] >= v[:, 3])
        & (v[:, 0] >= bounds.left)
        & (v[:, 0] <= bounds.right)
        & (v[:, 1] >= bounds.top)
        & (v[:, 1] <= bounds.bottom)
    )


def jitter_observation(observation, boxes, rng, sigma, maximum):
    """Jitter eligible fixations within their lines, preserving transitions.

    Rebuild maps and scalar features from the perturbed coordinates.
    """
    fix = observation["fixations"].copy(deep=True)
    original = fix[["x", "y"]].to_numpy(float)
    coords = original.copy()
    valid = measurement_valid(fix, observation["bounds"])
    eligible = moved = 0
    for i in range(len(fix)):
        line = fix.iloc[i]["line"]
        if (
            not valid[i]
            or not bool(fix.iloc[i]["valid_aoi"])
            or pd.isna(line)
            or int(line) not in boxes
        ):
            continue
        left, top, right, bottom = boxes[int(line)]
        x, y = original[i]
        if not (left <= x <= right and top <= y <= bottom):
            continue
        eligible += 1
        # Try at most eight draws within the assigned text line.
        for _ in range(8):
            candidate = original[i] + np.clip(rng.normal(0, sigma, 2), -maximum, maximum)
            if not (left <= candidate[0] <= right and top <= candidate[1] <= bottom):
                continue
            okay = True
            for j in (i - 1, i + 1):
                if j < 0 or j >= len(fix) or not valid[j]:
                    continue
                # Preserve direction and whether neighboring fixations coincide.
                if np.sign(candidate[0] - coords[j, 0]) != np.sign(original[i, 0] - original[j, 0]):
                    okay = False
                    break
                if np.array_equal(original[i], original[j]) != np.array_equal(candidate, coords[j]):
                    okay = False
                    break
            if okay:
                coords[i] = candidate
                moved += int(not np.array_equal(candidate, original[i]))
                break
    fix["x"] = coords[:, 0]
    fix["y"] = coords[:, 1]
    # Keep saccade endpoints aligned with the perturbed fixations.
    sac = observation["saccades"].copy(deep=True)
    if len(sac):
        if len(sac) != len(fix) - 1:
            raise ValueError("Unexpected saccade-to-fixation chain")
        sac["start_x"] = coords[:-1, 0]
        sac["start_y"] = coords[:-1, 1]
        sac["end_x"] = coords[1:, 0]
        sac["end_y"] = coords[1:, 1]
    image, scalar, _ = build_representation(
        fix, sac, observation["bounds"], "adhd_all_valid_horizontal_c3"
    )
    return image, np.asarray([scalar[k] for k in SCALAR_FEATURES], np.float32), eligible, moved


class EventStore:
    """Raw events verified against the preprocessing manifest."""

    def __init__(self, frame, source, stimuli):
        """Load stimuli and verify every manifest observation against raw events."""
        self.regions, self.material_files = material_regions(stimuli)
        self.source_hash = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        keys = {(int(r.subject_id), str(r.observation_id)): r for r in frame.itertuples()}
        self.items = {}
        audits = []
        for ob in iter_observations(Path(source)):
            key = (ob["subject_id"], str(ob["observation_id"]))
            if key not in keys:
                continue
            row = keys[key]
            if (
                int(ob["content_id"]) != int(row.content_id)
                or ob["segment_index"] != row.segment_index
                or ob["segment_count"] != row.segment_count
                or ob["stratify_label"] != row.stratify_label
            ):
                raise ValueError(f"Raw event identity mismatch: {key}")
            # Verify raw maps and scalars against the saved preprocessing output.
            image, scalar, _ = build_representation(
                ob["fixations"], ob["saccades"], ob["bounds"], "adhd_all_valid_horizontal_c3"
            )
            with np.load(row.resolved_tensor_path) as payload:
                if not np.array_equal(image, payload["image"]):
                    raise ValueError(f"Raw map reconstruction mismatch: {key}")
            expected = np.asarray([getattr(row, k) for k in SCALAR_FEATURES], float)
            actual = np.asarray([scalar[k] for k in SCALAR_FEATURES], float)
            if not np.allclose(expected, actual, rtol=1e-6, atol=1e-6):
                raise ValueError(f"Raw scalar reconstruction mismatch: {key}")
            # Freeze one-page records: their original page cannot be inferred.
            region = (
                self.regions.get((int(row.content_id), int(row.segment_index) + 1), {})
                if row.segment_count == 2
                else {}
            )
            self.items[key] = (ob, region)
            if len(self.items) % 500 == 0:
                print(
                    f"Raw reconstruction verified: {len(self.items)}/{len(keys)} observations",
                    flush=True,
                )
            eligible = 0
            for f in ob["fixations"].itertuples():
                if pd.notna(f.line) and int(f.line) in region and f.valid_aoi:
                    l, t, r, b = region[int(f.line)]
                    eligible += int(l <= f.x <= r and t <= f.y <= b)
            audits.append(
                dict(
                    subject_id=key[0],
                    observation_id=key[1],
                    content_id=row.content_id,
                    segment_index=row.segment_index,
                    segment_count=row.segment_count,
                    original_reconstruction_passed=True,
                    eligible_line_region_fixations=eligible,
                    skip_reason=(
                        "ambiguous_single_page"
                        if row.segment_count != 2
                        else "missing_material" if not region else ""
                    ),
                )
            )
        if set(self.items) != set(keys):
            raise ValueError("Missing raw observations for manifest")
        self.audit = pd.DataFrame(audits)


class AugmentedSubjectDataset(SubjectDataset):
    """Return participant inputs with optional training-time coordinate jitter."""

    def __init__(
        self, *args, events=None, probability=0.0, sigma=1.0, maximum=2.0, seed=42, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.events, self.probability, self.sigma, self.maximum, self.seed = (
            events,
            probability,
            sigma,
            maximum,
            seed,
        )
        self.epoch = 0
        self.audit = []

    def __getitem__(self, index):
        """Return a participant draw, applying jitter when selected."""
        index, draw = index if isinstance(index, tuple) else (index, index)
        item = super().__getitem__(int(index))
        sid = item["subject_id"]
        item["label"] = int(self.frame.loc[self.frame.subject_id.eq(sid), "target"].iloc[0])
        # Include the draw index so repeated samples can receive different jitter.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(draw), sid]))
        requested = self.events is not None and rng.random() < self.probability
        eligible = moved = changed_maps = 0
        if requested:
            groups = []
            for content, images, scalars in item["groups"]:
                rows = self.frame.loc[
                    self.frame.subject_id.eq(sid) & self.frame.content_id.astype(str).eq(content)
                ].sort_values("segment_index")
                images = images.clone()
                scalars = scalars.clone()
                for i, row in enumerate(rows.itertuples()):
                    ob, boxes = self.events.items[(sid, str(row.observation_id))]
                    if not boxes:
                        continue
                    image, values, n, m = jitter_observation(
                        ob, boxes, rng, self.sigma, self.maximum
                    )
                    eligible += n
                    moved += m
                    # Apply the saved normalization to rebuilt maps and scalars.
                    if m:
                        image = normalize_image(image, self.image_stats)
                        if self.map_channels != "all":
                            image = image[[int(c[1:]) - 1 for c in self.map_channels.split(",")]]
                        changed_maps += int(not np.array_equal(image, images[i].numpy()))
                        images[i] = torch.from_numpy(image)
                        scalars[i] = torch.from_numpy(
                            ((values - self.scalar_stats.mean) / self.scalar_stats.std).astype(
                                np.float32
                            )
                        )
                groups.append((content, images, scalars))
            item["groups"] = groups
        # Track requested jitter separately from actual coordinate changes.
        self.audit.append(
            dict(
                epoch=self.epoch,
                draw=int(draw),
                subject_id=sid,
                target=item["label"],
                augmentation_requested=bool(requested),
                eligible_fixations=eligible,
                moved_fixations=moved,
                changed_map_observations=changed_maps,
            )
        )
        return item
