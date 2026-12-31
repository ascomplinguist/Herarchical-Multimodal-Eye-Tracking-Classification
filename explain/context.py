"""Load a held-out fold and verify its same-fold binary predictions before XAI."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from checkpointing.checkpoint_runtime import (
    identity_digest as _digest,
    load_model as _load_model,
    load_archived_inputs,
    normalization_stats,
    check_prediction_provenance,
)
from modeling.data import ImageStats, ScalarStats, SubjectDataset, TensorCache, validate_manifest


@dataclass
class ExplainContext:
    """Model, normalized inputs and reference predictions for one fold."""

    model: torch.nn.Module
    dataset: SubjectDataset
    frame: pd.DataFrame
    predictions: pd.DataFrame
    image_stats: ImageStats
    scalar_stats: ScalarStats
    fold: int
    checkpoint_sha256: str
    checkpoint_path: Path
    legacy: bool
    mode: str = "reproduce"


def _pair_frame(frame: pd.DataFrame, identity: dict) -> pd.DataFrame:
    """Select an ADHD subtype task and apply its binary labels."""
    mapping = {int(key): int(value) for key, value in identity["group_to_target"].items()}
    selected = frame.loc[frame.stratify_label.isin(mapping)].copy()
    if selected.empty:
        raise ValueError("No participants match the saved ADHD subtype task")
    selected["label"] = selected.stratify_label.map(mapping).astype(int)
    return selected


def _check_new_experiment(
    experiment: Path, checkpoint: Path, identity: dict, frame: pd.DataFrame, pairwise: bool
) -> None:
    """Check a trained checkpoint against the saved experiment and split."""
    experiment = experiment.resolve()
    if experiment not in checkpoint.resolve().parents:
        raise ValueError("Checkpoint is outside the supplied experiment")
    if not (experiment / "arguments.json").is_file():
        raise ValueError("Experiment arguments.json is missing")
    folds = json.loads((experiment / "splits.json").read_text())["folds"]
    split = identity.get("split", identity)
    source = next((item for item in folds if int(item["fold"]) == int(split["fold"])), None)
    if source is None:
        raise ValueError("Checkpoint fold is absent from experiment splits")
    if pairwise:
        allowed = set(frame.subject_id.astype(int))
        source = {
            key: [int(value) for value in source[key] if int(value) in allowed]
            for key in ("train_ids", "validation_ids", "test_ids")
        }
    for role in ("train_ids", "validation_ids", "test_ids"):
        if sorted(map(int, source[role])) != sorted(map(int, split[role])):
            raise ValueError(f"Checkpoint {role} differs from experiment")
    source_fingerprint = (
        frame.attrs["source_dataset_fingerprint"]
        if pairwise
        else frame.attrs["dataset_fingerprint"]
    )
    if pairwise:
        mapping = {int(key): int(value) for key, value in identity["group_to_target"].items()}
        expected = _digest(
            {
                "task": identity["task"],
                "pair_task": identity["pair_task"],
                "source": source_fingerprint,
                "group_to_target": mapping,
                "subjects": sorted(frame.subject_id.astype(int).unique().tolist()),
            }
        )
    else:
        expected = source_fingerprint
    if identity["dataset_fingerprint"] != expected:
        raise ValueError("Checkpoint data fingerprint differs from current manifest")


def load_context(
    checkpoint: Path,
    manifest: Path,
    predictions: Path,
    device: torch.device,
    compatibility: Path | None = None,
    experiment: Path | None = None,
    prediction_tolerance: float = 5e-4,
    mode: str = "reproduce",
) -> ExplainContext:
    """Load a reading model and its inputs, checking prediction provenance."""
    if mode not in {"reproduce", "new-data"}:
        raise ValueError("Unknown XAI mode")
    if (compatibility is None) == (experiment is None):
        raise ValueError("Provide exactly one of compatibility or experiment")
    if prediction_tolerance < 0 or not np.isfinite(prediction_tolerance):
        raise ValueError("Invalid prediction tolerance")
    if compatibility is not None:
        saved, frame, proof, ids = load_archived_inputs(checkpoint, compatibility, manifest, mode)
    else:
        if mode != "reproduce":
            raise ValueError(
                "new-data currently requires a published archived-checkpoint compatibility report"
            )
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        identity = saved["identity"]
        if saved.get("fingerprint") != _digest(identity):
            raise ValueError("Checkpoint identity hash mismatch")
        arguments = json.loads((experiment / "arguments.json").read_text())
        dataset_name = arguments.get(
            "dataset", "adhd" if saved.get("task") == "adhd_pairwise_binary" else None
        )
        if dataset_name is None:
            raise ValueError("Experiment does not identify its dataset")
        frame = validate_manifest(manifest, dataset_name)
        frame.attrs["manifest_path"] = str(manifest.resolve())
        pairwise = saved.get("task") in {"taiwan_pairwise_binary", "adhd_pairwise_binary"}
        if pairwise:
            if dataset_name != "adhd":
                raise ValueError("ADHD pairwise checkpoint requires an ADHD manifest")
            source_fingerprint = frame.attrs["dataset_fingerprint"]
            frame = _pair_frame(frame, identity)
            frame.attrs["source_dataset_fingerprint"] = source_fingerprint
        _check_new_experiment(experiment, checkpoint, identity, frame, pairwise)
        split = identity.get("split", identity)
        ids = [int(value) for value in split["test_ids"]]
    identity = saved["identity"]
    split = identity.get("split", identity)
    if (
        not ids
        or len(ids) != len(set(ids))
        or not set(ids).issubset(set(frame.subject_id.astype(int)))
    ):
        raise ValueError("Checkpoint has invalid or missing selected participant IDs")
    if saved.get("monitor") not in {"validation_loss_then_auroc", "loss"}:
        raise ValueError("XAI requires the validation-loss-selected checkpoint")
    if saved["normalization"] != json.loads((checkpoint.parent / "normalization.json").read_text()):
        raise ValueError("Checkpoint normalization differs from fold normalization.json")
    model, channels = _load_model(saved, device)
    config = identity["model"]
    if (
        config.get("input_mode") != "multimodal"
        or channels != "all"
        or config.get("image_channels") != 3
    ):
        raise ValueError("Manuscript joint IG requires the full three-map multimodal model")
    image, scalar = normalization_stats(saved["normalization"])
    dataset = SubjectDataset(frame, ids, TensorCache(), image, scalar)
    original = pd.read_csv(predictions).set_index("subject_id")
    if not original.index.is_unique:
        raise ValueError("Prediction participant IDs must be unique")
    if set(original.index.astype(int)) != set(ids) or not {
        "label",
        "probability",
        "predicted",
        "threshold",
    }.issubset(original):
        raise ValueError("Predictions must cover exactly the selected participants")
    numeric = original[["label", "probability", "predicted", "threshold"]].to_numpy(float)
    if (
        not np.isfinite(numeric).all()
        or not original.label.isin([0, 1]).all()
        or not original.predicted.isin([0, 1]).all()
    ):
        raise ValueError("Invalid prediction values or diagnostic labels")
    if not original.probability.between(0, 1).all() or not (original.threshold == 0.5).all():
        raise ValueError("Predictions require probabilities in [0, 1] and threshold 0.5")
    check_prediction_provenance(predictions, checkpoint, frame, mode, int(split["fold"]))
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return ExplainContext(
        model,
        dataset,
        frame,
        original,
        image,
        scalar,
        int(split["fold"]),
        checksum,
        checkpoint.resolve(),
        compatibility is not None,
        mode,
    )
