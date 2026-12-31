"""Manifest validation, leakage-safe normalization, and hierarchical batches."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import OUT_SIZE, SCALAR_FEATURES, SCALAR_SCHEMA_VERSION, STRUCTURE_SCHEMA_VERSION
from .representation_reading import tensor_sha256
from .map_schema import metadata as map_metadata, frame_channels
from .asd_schema import ASD_METADATA, asd_metadata, scalar_features


@dataclass(frozen=True)
class ImageStats:
    """Store training-fold map clipping and normalization values."""
    clip: np.ndarray
    mean: np.ndarray
    std: np.ndarray


@dataclass(frozen=True)
class ScalarStats:
    """Store training-fold scalar centering and scaling values."""
    mean: np.ndarray
    std: np.ndarray
    method: str = "standard"


class TensorCache:
    """Cache validated map tensors by path."""
    def __init__(self) -> None:
        """Initialize an empty tensor cache indexed by file path."""
        self.items: dict[str, np.ndarray] = {}

    def get(self, path: str) -> np.ndarray:
        """Load and validate a map tensor once, then reuse the cached array."""
        if path not in self.items:
            with np.load(path) as payload:
                image = payload["image"]
            if (image.ndim != 3 or image.shape[0] not in (3,4) or image.shape[1:] != (OUT_SIZE, OUT_SIZE)) or image.dtype != np.float32 or not np.isfinite(image).all():
                raise ValueError(f"Invalid tensor: {path}")
            self.items[path] = image
        return self.items[path]


def validate_manifest(path: Path, dataset: str | None = None, *, require_study_cohort: bool = True) -> pd.DataFrame:
    """Validate dataset schema, participant/content structure, scalar values and referenced map tensors.
       Set require_study_cohort=False only for compatible supplied-data inference.
    """
    path = path.resolve()
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("Manifest contains no recordings")
    if "dataset" not in frame:
        raise ValueError("Manifest missing dataset")
    features = scalar_features(frame)
    is_asd = frame.dataset.iloc[0] == "asd"
    required = {
        "dataset", "subject_id", "observation_id", "content_id", "segment_index", "segment_count",
        "label", "stratify_label", "tensor_path", "tensor_sha256",
        "representation_version", "scalar_schema_version", "structure_schema_version", "scalar_feature_order",
        *features,
    }
    if is_asd:
        required.update(ASD_METADATA)
        required.update({"screen_width", "screen_height", "output_size", "gaussian_sigma_px", "roi_definition"})
    missing = required - set(frame)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    values = frame.dataset.astype(str).unique()
    if len(values) != 1 or values[0] not in {"adhd", "dyslexia", "asd"}:
        raise ValueError("Manifest must contain exactly one known dataset")
    if dataset is not None and values[0] != dataset:
        raise ValueError(f"Requested {dataset}, manifest contains {values[0]}")
    if require_study_cohort and values[0] == "dyslexia" and (frame.subject_id.nunique(), len(frame)) != (70, 210):
        raise ValueError("Unexpected dataset dimensions, expected (70, 210)")
    if values[0] == "adhd" and frame.subject_id.nunique() == 0:
        raise ValueError("ADHD must contain at least one subject")
    if frame.duplicated(["subject_id", "observation_id"]).any():
        raise ValueError("Duplicate subject observation")
    if not frame.label.isin([0, 1]).all():
        raise ValueError("Labels must be binary")
    if (frame.groupby("subject_id").label.nunique() != 1).any() or (frame.groupby("subject_id").stratify_label.nunique() != 1).any():
        raise ValueError("Inconsistent subject labels")
    # Supplied data may have fewer people/contents; every existing recording remains checked.
    for name in ("subject_id", "segment_index", "segment_count", "label", "stratify_label"):
        values_numeric = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values_numeric).all() or not (values_numeric == np.floor(values_numeric)).all():
            raise ValueError(f"Invalid integer field: {name}")
    if frame.content_id.isna().any() or frame.observation_id.isna().any():
        raise ValueError("Missing content or observation identifier")
    if values[0] in {"dyslexia", "asd"} and not (frame.label == frame.stratify_label).all():
        raise ValueError("Binary diagnosis labels and stratification labels must agree")
    allowed_labels = {1, 2, 3} if values[0] == "adhd" else {0, 1}
    if not frame.stratify_label.isin(allowed_labels).all():
        raise ValueError("Invalid diagnostic labels")
    if values[0] == "adhd" and not (frame.label == (frame.stratify_label != 1).astype(int)).all():
        raise ValueError("ADHD labels must encode Control=1, ADHD-C=2, ADHD-I=3")
    content_counts = frame.groupby("subject_id").content_id.nunique()
    if require_study_cohort and values[0] == "dyslexia" and (content_counts != 3).any():
        raise ValueError("Every Dyslexia subject must contain 3 contents")
    if values[0] == "adhd" and ((content_counts < 1) | (content_counts > 22)).any():
        raise ValueError("Every ADHD subject must contain between 1 and 22 contents")
    segment_counts = []
    for key, segments in frame.groupby(["subject_id", "content_id"]):
        declared = segments.segment_count.unique()
        indices = sorted(segments.segment_index.astype(int).tolist())
        if len(declared) != 1 or int(declared[0]) != len(segments) or indices != list(range(len(segments))):
            raise ValueError(f"Invalid segment structure for {key}")
        segment_counts.append(len(segments))
    if values[0] == "dyslexia" and set(segment_counts) != {1}:
        raise ValueError("Dyslexia contents must have one segment")
    if values[0] == "adhd" and not set(segment_counts).issubset({1, 2}):
        raise ValueError("ADHD contents must have one or two segments")
    versions = frame.representation_version.unique()
    if len(versions) != 1 or versions[0] not in (6, 7, 8):
        raise ValueError("Unsupported or mixed representation version")
    schema = map_metadata({6: "adhd_all_valid_horizontal_c3", 7: "dyslexia_all_valid_horizontal_c3", 8: "asd_all_valid_horizontal_c3"}[int(versions[0])])
    if (values[0] == "dyslexia") != (int(versions[0]) == 7):
        raise ValueError("Dataset/representation version mismatch")
    if is_asd != (int(versions[0]) == 8):
        raise ValueError("ASD requires representation v8")
    channels = schema["image_channels"]
    expected_meta = {**schema,
        "scalar_schema_version": SCALAR_SCHEMA_VERSION,
        "structure_schema_version": STRUCTURE_SCHEMA_VERSION,
        "scalar_feature_order": "|".join(features),
    }
    if is_asd:
        expected_meta.update(asd_metadata(versions[0]))
        expected_meta.update({"output_size": OUT_SIZE, "gaussian_sigma_px": 2.0})
        if not (frame.label == frame.stratify_label).all():
            raise ValueError("ASD stratify labels must equal binary labels")
        for name in ("subject_id", "segment_index", "segment_count"):
            values_numeric = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values_numeric).all() or not (values_numeric == np.floor(values_numeric)).all():
                raise ValueError(f"Invalid ASD integer field: {name}")
        if (frame.subject_id <= 0).any() or frame.content_id.isna().any():
            raise ValueError("Invalid ASD subject or content")
        dimensions = frame[["screen_width", "screen_height"]].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(dimensions.to_numpy()).all() or (dimensions <= 0).any().any() or len(dimensions.drop_duplicates()) != 1:
            raise ValueError("Invalid or mixed ASD screen dimensions")
        width, height = dimensions.iloc[0]
        if not (frame.roi_definition == f"fixed_screen_{width:g}x{height:g}").all():
            raise ValueError("ASD ROI does not match screen dimensions")
    for column, expected_value in expected_meta.items():
        if column not in frame:
            raise ValueError(f"Manifest missing metadata: {column}")
        unique = frame[column].astype(str).unique()
        if len(unique) != 1 or unique[0] != str(expected_value):
            raise ValueError(f"Unexpected {column}: {unique}")
    scalar = frame[list(features)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(scalar.to_numpy()).all():
        raise ValueError("Non-finite scalar feature")
    resolved = []
    for row in frame.itertuples(index=False):
        candidate = Path(str(row.tensor_path))
        tensor_path = candidate if candidate.is_absolute() else (path.parent / candidate).resolve()
        if not tensor_path.is_file():
            raise FileNotFoundError(tensor_path)
        with np.load(tensor_path) as payload:
            image = payload["image"]
        if image.shape != (channels, OUT_SIZE, OUT_SIZE) or image.dtype != np.float32 or not np.isfinite(image).all():
            raise ValueError(f"Invalid tensor: {tensor_path}")
        if tensor_sha256(image) != str(row.tensor_sha256):
            raise ValueError(f"Tensor checksum mismatch: {tensor_path}")
        resolved.append(str(tensor_path))
    result = frame.copy()
    result[list(features)] = scalar
    result["resolved_tensor_path"] = resolved
    result.attrs["dataset_fingerprint"] = dataset_fingerprint(frame)
    return result


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Compute a dataset identity from sorted observation metadata and tensor hashes."""
    columns = ["representation_name", "image_channels", "c1_definition", "c2_definition", "c3_definition", "c4_definition", "off_aoi_definition", "roi_definition", "output_size", "gaussian_sigma_px", "dataset", "subject_id", "observation_id", "content_id", "segment_index", "segment_count", "label", "stratify_label", "tensor_sha256", "representation_version", "scalar_schema_version", "structure_schema_version", "scalar_feature_order", *scalar_features(frame)]
    if frame.dataset.iloc[0] == "asd":
        columns += [k for k in ASD_METADATA if k not in columns]
        columns += ["screen_width", "screen_height", "recording_id", "source_file", "source_first_line", "source_last_line", "source_sha256", "stimulus"]
    columns.remove("c4_definition")
    records = frame[columns].sort_values(["subject_id", "content_id", "segment_index"]).to_dict("records")
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fit_fold_stats(frame: pd.DataFrame, subject_ids: Sequence[int], cache: TensorCache, percentile: float) -> tuple[ImageStats, ScalarStats]:
    """Estimate map clipping and normalization and scalar scaling from training participants only."""
    channels = frame_channels(frame)
    selected = frame[frame.subject_id.isin([int(value) for value in subject_ids])]
    positives: list[list[np.ndarray]] = [[] for _ in range(channels)]
    for path in selected.resolved_tensor_path:
        image = cache.get(path)
        for channel in range(channels):
            value = image[channel][image[channel] > 0]
            if value.size:
                positives[channel].append(value)
    clip = np.asarray([max(float(np.percentile(np.concatenate(values), percentile)), 1e-6) if values else 1.0 for values in positives], dtype=np.float32)
    total = np.zeros(channels, np.float64)
    square = np.zeros(channels, np.float64)
    count = 0
    for path in selected.resolved_tensor_path:
        scaled = np.minimum(cache.get(path), clip[:, None, None]) / clip[:, None, None]
        total += scaled.sum((1, 2), dtype=np.float64)
        square += np.square(scaled, dtype=np.float64).sum((1, 2))
        count += OUT_SIZE * OUT_SIZE
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 1e-12))
    scalar_values = selected[list(scalar_features(frame))].to_numpy(np.float32)
    from modeling.scalar_scaling import scalar_parameters
    scalar_mean, scalar_std = scalar_parameters(scalar_values)
    return ImageStats(clip, mean.astype(np.float32), std.astype(np.float32)), ScalarStats(scalar_mean.astype(np.float32), scalar_std.astype(np.float32), "standard")


def normalize_image(image: np.ndarray, stats: ImageStats) -> np.ndarray:
    """Apply stored channel clipping, scaling and standardization to a map tensor."""
    scaled = np.minimum(image, stats.clip[:, None, None]) / stats.clip[:, None, None]
    return ((scaled - stats.mean[:, None, None]) / stats.std[:, None, None]).astype(np.float32)


class SubjectDataset(Dataset):
    """Group normalized recordings by content for each participant."""
    def __init__(self, frame: pd.DataFrame, subject_ids: Sequence[int], cache: TensorCache, image_stats: ImageStats, scalar_stats: ScalarStats, sequence_stats=None, content_ids=(), map_channels="all") -> None:
        """Select participants and store map/scalar statistics, channel selection and optional sequence settings."""
        self.frame = frame[frame.subject_id.isin([int(x) for x in subject_ids])]
        self.subject_ids = sorted(self.frame.subject_id.unique().astype(int).tolist())
        self.cache, self.image_stats, self.scalar_stats = cache, image_stats, scalar_stats
        if map_channels not in {"all", "c1", "c2", "c3", "c1,c2", "c1,c3", "c2,c3"}:raise ValueError("Invalid map channel selection")
        self.map_channels = map_channels
        self.sequence_stats = sequence_stats
        self.sequence_cache = {}
        self.content_ids = tuple(content_ids)
        if self.content_ids and not set(self.frame.content_id.astype(str)).issubset(self.content_ids):
            raise ValueError("Unknown content ID outside saved content order")

    def __len__(self) -> int:
        """Return the number of participants in this dataset view."""
        return len(self.subject_ids)

    def __getitem__(self, index: int):
        """Return one participant with normalized recordings grouped by content and optional aligned sequences."""
        subject_id = self.subject_ids[index]
        rows = self.frame[self.frame.subject_id == subject_id]
        groups = []
        sequence_groups = []
        grouped = list(rows.groupby("content_id", sort=True))
        if self.content_ids:
            grouped.sort(key=lambda pair: self.content_ids.index(str(pair[0])))
        for content_id, segments in grouped:
            segments = segments.sort_values("segment_index")
            images = np.stack([normalize_image(self.cache.get(path), self.image_stats) for path in segments.resolved_tensor_path])
            if self.map_channels != "all":
                channel_indices = [int(c[1:]) - 1 for c in self.map_channels.split(",")]
                images = images[:, channel_indices]
            scalars = (segments[list(scalar_features(self.frame))].to_numpy(np.float32) - self.scalar_stats.mean) / self.scalar_stats.std
            groups.append((str(content_id), torch.from_numpy(images), torch.from_numpy(scalars.astype(np.float32))))
            if self.sequence_stats is not None:
                from .sequence import observation_chains
                sequence_groups.append([observation_chains(row,self.sequence_stats,self.sequence_cache) for row in segments.itertuples()])
        result = {"subject_id": subject_id, "label": float(rows.label.iloc[0]), "groups": groups}
        if self.content_ids: result["content_order"] = self.content_ids
        if self.sequence_stats is not None:result["sequence_groups"]=sequence_groups
        return result


def _content_order(items):
    """Read the shared content order and reject inconsistent ordering within a batch."""
    order = tuple(items[0].get("content_order", ()))
    if any(tuple(item.get("content_order", ())) != order for item in items):
        raise ValueError("Inconsistent content order in batch")
    return order


def collate_subjects(items: list[dict]) -> dict:
    """Pad participant/content/recording axes and construct masks marking actual recordings."""
    batch = len(items)
    order = _content_order(items)
    if order and "sequence_groups" in items[0]:
        # LSTM owner indices follow the flattened valid segment order.
        aligned = []
        for item in items:
            pairs = sorted(zip(item["groups"], item["sequence_groups"]), key=lambda pair: order.index(pair[0][0]))
            aligned.append(dict(item, groups=[p[0] for p in pairs], sequence_groups=[p[1] for p in pairs]))
        items = aligned
    max_groups = len(order) if order else max(len(item["groups"]) for item in items)
    max_segments = max(group[1].shape[0] for item in items for group in item["groups"])
    channels = int(items[0]["groups"][0][1].shape[1])
    images = torch.zeros(batch, max_groups, max_segments, channels, OUT_SIZE, OUT_SIZE)
    scalars = torch.zeros(batch, max_groups, max_segments, len(SCALAR_FEATURES))
    segment_mask = torch.zeros(batch, max_groups, max_segments, dtype=torch.bool)
    content_ids = []
    for b, item in enumerate(items):
        ids = []
        for g, (content_id, group_images, group_scalars) in enumerate(item["groups"]):
            if order: g = order.index(content_id)
            segments = group_images.shape[0]
            images[b, g, :segments] = group_images
            scalars[b, g, :segments] = group_scalars
            segment_mask[b, g, :segments] = True
            ids.append(content_id)
        content_ids.append(list(order) if order else ids)
    result = {
        "images": images, "scalars": scalars, "segment_mask": segment_mask,
        "group_mask": segment_mask.any(2),
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.float32),
        "subject_ids": torch.tensor([item["subject_id"] for item in items], dtype=torch.long),
        "content_ids": content_ids,
    }
    if "sequence_groups" in items[0]:
        from .sequence import add_sequences_to_batch
        return add_sequences_to_batch(result,items)
    return result


def collate_subjects_packed(items: list[dict]) -> dict:
    """Pack valid recordings and retain indices linking recordings to contents and participants.
    
    Original implementation notes:
    Pack observations while preserving segment/content/subject hierarchy.
    """
    images, scalars, observation_groups = [], [], []
    group_subjects, group_positions, content_ids = [], [], []
    group_index = 0
    order = _content_order(items)
    for subject_index, item in enumerate(items):
        ids = []
        for position, (content_id, group_images, group_scalars) in enumerate(item["groups"]):
            segment_count = group_images.shape[0]
            images.append(group_images)
            scalars.append(group_scalars)
            observation_groups.extend([group_index] * segment_count)
            group_subjects.append(subject_index)
            group_positions.append(order.index(content_id) if order else position)
            ids.append(content_id)
            group_index += 1
        content_ids.append(list(order) if order else ids)
    result = {
        "packed_images": torch.cat(images),
        "packed_scalars": torch.cat(scalars),
        "observation_group_index": torch.tensor(observation_groups, dtype=torch.long),
        "group_subject_index": torch.tensor(group_subjects, dtype=torch.long),
        "group_position": torch.tensor(group_positions, dtype=torch.long),
        "num_subjects": len(items),
        "max_groups": len(order) if order else max(map(len, content_ids)),
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.float32),
        "subject_ids": torch.tensor([item["subject_id"] for item in items], dtype=torch.long),
        "content_ids": content_ids,
    }

    if "sequence_groups" in items[0]:
        from .sequence import add_sequences_to_batch
        return add_sequences_to_batch(result,items)
    return result

def make_loader(dataset: SubjectDataset, batch_size: int, shuffle: bool, num_workers: int, seed: int) -> DataLoader:
    """Create a seeded data loader using the appropriate padded or packed collation."""
    generator = torch.Generator().manual_seed(seed)
    is_asd = not dataset.frame.empty and dataset.frame.dataset.iloc[0] == "asd"
    collate = collate_subjects_packed if is_asd else collate_subjects
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, collate_fn=collate, generator=generator)
