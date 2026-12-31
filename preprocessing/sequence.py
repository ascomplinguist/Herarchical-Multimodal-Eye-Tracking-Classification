"""Fixation chains, validated sidecars and training-fold-only sequence scaling."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence

FEATURES = (
    "x_over_width",
    "y_over_height",
    "log1p_duration_ms",
    "dx_over_width",
    "dy_over_height",
    "log1p_onset_delta_ms",
    "is_chain_start",
)
SCHEMA_VERSION = 1


def build_chains(fixations, width, height, max_gap_ms=None):
    """Build normalized fixation chains, splitting at invalid events or timing gaps.

    Retain original adjacency; never connect fixations across an invalid row.
    """
    if min(width, height) <= 0 or (
        max_gap_ms is not None and (not np.isfinite(max_gap_ms) or max_gap_ms < 0)
    ):
        raise ValueError("Invalid screen dimensions or gap threshold")
    chains = []
    current = []
    previous = None
    numeric = fixations[["x", "y", "duration_ms", "start_ms", "end_ms"]].apply(
        pd.to_numeric, errors="coerce"
    )
    for x, y, d, start, end in numeric.itertuples(index=False, name=None):
        valid = (
            np.isfinite([x, y, d, start, end]).all()
            and d >= 0
            and end >= start
            and 0 <= x <= width
            and 0 <= y <= height
        )
        if not valid:
            if current:
                chains.append(np.asarray(current, np.float32))
            current = []
            previous = None
            continue
        new = previous is None
        if previous is not None:
            px, py, ps, pe = previous
            new = start <= ps or start < pe or (max_gap_ms is not None and start - pe > max_gap_ms)
            if new:
                if current:
                    chains.append(np.asarray(current, np.float32))
                current = []
        dx = 0.0 if new else (x - previous[0]) / width
        dy = 0.0 if new else (y - previous[1]) / height
        dt = 0.0 if new else start - previous[2]
        current.append([x / width, y / height, np.log1p(d), dx, dy, np.log1p(dt), float(new)])
        previous = (x, y, start, end)
    if current:
        chains.append(np.asarray(current, np.float32))
    return chains


def array_digest(values, offsets):
    """Hash the sequence values and chain offsets for integrity checks."""
    digest = hashlib.sha256()
    for a in [values, offsets]:
        digest.update(str(a.dtype).encode())
        digest.update(np.asarray(a.shape, np.int64).tobytes())
        digest.update(a.tobytes())
    return digest.hexdigest()


def load_arrays(path, expected_hash=None):
    """Load sequence arrays and validate shape, dtype, chain markers and an optional checksum."""
    with np.load(path, allow_pickle=False) as payload:
        values = payload["values"]
        offsets = payload["chain_offsets"]
    if (
        values.dtype != np.float32
        or values.ndim != 2
        or values.shape[1] != len(FEATURES)
        or not len(values)
        or not np.isfinite(values).all()
        or offsets.dtype != np.int64
        or offsets.ndim != 1
        or len(offsets) < 2
        or offsets[0] != 0
        or offsets[-1] != len(values)
        or (np.diff(offsets) <= 0).any()
    ):
        raise ValueError(f"Invalid sequence arrays: {path}")
    starts = offsets[:-1]
    indicator = np.zeros(len(values), np.float32)
    indicator[starts] = 1
    if not np.array_equal(values[:, 6], indicator) or not (values[starts, 3:6] == 0).all():
        raise ValueError(f"Invalid chain start markers: {path}")
    if expected_hash and array_digest(values, offsets) != expected_hash:
        raise ValueError(f"Sequence checksum mismatch: {path}")
    return values, offsets


def attach_sequences(frame, path):
    """Attach sequence files to their exact map observations.

    Verify map hashes and dataset identity before updating the fingerprint.
    """
    path = Path(path).resolve()
    seq = pd.read_csv(path)
    meta = json.loads((path.parent / "metadata.json").read_text())
    if meta["map_dataset_fingerprint"] != frame.attrs["dataset_fingerprint"]:
        raise ValueError("Sequence sidecar belongs to a different map dataset")
    if (
        meta["sequence_feature_order"] != list(FEATURES)
        or meta["sequence_schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError("Unknown sequence schema")
    keys = ["subject_id", "observation_id"]
    if seq.duplicated(keys).any() or len(seq) != len(frame):
        raise ValueError("Duplicate or missing sequence observations")
    m = frame.merge(
        seq, on=keys, how="left", validate="one_to_one", suffixes=("", "_sequence"), indicator=True
    )
    if (m["_merge"] != "both").any():
        raise ValueError("Missing sequence observations")
    for name in ["content_id", "segment_index", "label", "tensor_sha256"]:
        if not (m[name].astype(str) == m[name + "_sequence"].astype(str)).all():
            raise ValueError(f"Sequence/map alignment mismatch: {name}")
    paths = []
    for row in m.itertuples():
        candidate = (path.parent / row.sequence_path).resolve()
        values, offsets = load_arrays(candidate, row.sequence_sha256)
        if len(values) != row.sequence_length or len(offsets) - 1 != row.chain_count:
            raise ValueError("Sequence length metadata mismatch")
        if row.sequence_schema_version != SCHEMA_VERSION or row.sequence_feature_order != "|".join(
            FEATURES
        ):
            raise ValueError("Mixed sequence schemas")
        paths.append(str(candidate))
    columns = [
        "sequence_path",
        "sequence_sha256",
        "sequence_length",
        "chain_count",
        "sequence_schema_version",
        "sequence_feature_order",
    ]
    result = m.drop(
        columns=[
            "_merge",
            *[c + "_sequence" for c in ["content_id", "segment_index", "label", "tensor_sha256"]],
        ]
    )
    result["resolved_sequence_path"] = paths
    result.attrs = frame.attrs.copy()
    records = result[keys + columns].sort_values(keys).to_dict("records")
    identity = {
        "map_fingerprint": frame.attrs["dataset_fingerprint"],
        "records": records,
        "policy": meta["chain_policy"],
    }
    result.attrs["dataset_fingerprint"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    result.attrs["sequence_manifest"] = str(path)
    return result


@dataclass(frozen=True)
class SequenceStats:
    """Store fixation-sequence normalization values."""

    mean: np.ndarray
    std: np.ndarray

    def serializable(self):
        """Convert sequence normalization statistics to a JSON-compatible dictionary."""
        return dict(
            mean=self.mean.tolist(),
            std=self.std.tolist(),
            feature_order=list(FEATURES),
            fit="training_subjects_valid_fixations_only",
            indicator_standardized=False,
        )


def fit_sequence_stats(frame, subject_ids):
    """Fit sequence means and standard deviations using only the specified training participants."""
    selected = frame[frame.subject_id.isin(subject_ids)]
    total = np.zeros(6, np.float64)
    square = np.zeros(6, np.float64)
    count = 0
    for row in selected.itertuples():
        values, _ = load_arrays(row.resolved_sequence_path, row.sequence_sha256)
        x = values[:, :6].astype(np.float64)
        total += x.sum(0)
        square += (x * x).sum(0)
        count += len(x)
    if not count:
        raise ValueError("No training sequence events")
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 0))
    std[std < 1e-6] = 1
    return SequenceStats(np.r_[mean, 0].astype(np.float32), np.r_[std, 1].astype(np.float32))


def observation_chains(row, stats, cache=None):
    """Load and standardize one recording and return its chains as tensors, optionally using a cache."""
    key = row.resolved_sequence_path
    if cache is not None and key in cache:
        values, offsets = cache[key]
    else:
        values, offsets = load_arrays(key, row.sequence_sha256)
        if cache is not None:
            cache[key] = (values, offsets)
    values = (values - stats.mean) / stats.std
    return [torch.from_numpy(values[a:b].copy()) for a, b in zip(offsets[:-1], offsets[1:])]


def add_sequences_to_batch(batch, items):
    """Pad fixation chains and attach chain lengths and observation-owner indices to a batch."""
    chains = []
    owners = []
    observation = 0
    for item in items:
        for group in item["sequence_groups"]:
            for sequence in group:
                if not sequence:
                    raise ValueError("Observation contains no valid sequence")
                chains.extend(sequence)
                owners.extend([observation] * len(sequence))
                observation += 1
    batch["sequence_values"] = pad_sequence(chains, batch_first=True)
    batch["sequence_lengths"] = torch.tensor([len(c) for c in chains], dtype=torch.long)
    batch["sequence_observation_index"] = torch.tensor(owners, dtype=torch.long)
    return batch
