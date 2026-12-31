"""Load archived CNN checkpoints and verify the inputs used for inference/XAI."""
from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modeling.data import (ImageStats, ScalarStats, SubjectDataset, TensorCache,
                           collate_subjects, dataset_fingerprint, validate_manifest)
from modeling.models import ModelConfig, UnifiedSubjectModel


def identity_digest(value: object) -> str:
    """Hash identity metadata using the original JSON convention."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_model(saved: dict, device: torch.device) -> tuple[UnifiedSubjectModel, str]:
    """Strictly load compatible binary CNN weights into the current model."""
    config = dict(saved["identity"]["model"])
    known = {field.name for field in fields(ModelConfig)}
    if config.get("model_name") != "cnn" or config.get("aggregation") != "gated_attention" or config.get("num_classes", 1) != 1:
        raise ValueError("Only binary CNN gated-attention checkpoints are supported")
    if config.get("sequence_hidden_dim", 0) or config.get("content_ids") or config.get("image_channels") not in (1, 2, 3):
        raise ValueError("Unsupported sequence, content embedding or image-channel configuration")
    obsolete = {"pretrained", "weights_path", "freeze_backbone", "sequence_hidden_dim", "sequence_state"}
    if config.get("pretrained") or config.get("freeze_backbone") or config.get("weights_path"):
        raise ValueError("Pretrained or frozen backbones are outside this compatibility mode")
    extra = set(config) - known - obsolete
    if extra:
        raise ValueError(f"Unknown legacy model settings: {sorted(extra)}")
    model = UnifiedSubjectModel(ModelConfig(**{key: value for key, value in config.items() if key in known})).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model, config.get("map_channels", "all")


def predict(model: UnifiedSubjectModel, frame: pd.DataFrame, ids: list[int], norm: dict,
             map_channels: str, device: torch.device) -> pd.DataFrame:
    """Predict held-out participants with the checkpoint's saved normalization."""
    image, scalar = normalization_stats(norm)
    dataset = SubjectDataset(frame, ids, TensorCache(), image, scalar, map_channels)
    if set(dataset.subject_ids) != set(ids):
        raise ValueError("Held-out participants are missing from the current manifest")
    rows = []
    with torch.inference_mode():
        for item in dataset:
            batch = collate_subjects([item])
            logit, _ = model(*(batch[name].to(device) for name in ("images", "scalars", "segment_mask", "group_mask")))
            z = float(logit.item())
            rows.append({"subject_id": int(item["subject_id"]), "label": int(item["label"]),
                         "logit": z, "probability": float(torch.sigmoid(logit).item())})
    return pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)



def normalization_stats(norm: dict) -> tuple[ImageStats, ScalarStats]:
    """Validate and restore saved fold statistics without fitting new data."""
    image = ImageStats(*(np.asarray(norm[key], np.float32) for key in
                         ("image_clip", "image_mean", "image_std")))
    scalar = ScalarStats(np.asarray(norm["scalar_mean"], np.float32),
                         np.asarray(norm["scalar_std"], np.float32), norm.get("scalar_scaling", "standard"))
    arrays = (image.clip, image.mean, image.std, scalar.mean, scalar.std)
    if any(value.shape != ((3,) if i < 3 else (12,)) or not np.isfinite(value).all()
           for i, value in enumerate(arrays)):
        raise ValueError("Invalid saved normalization dimensions or values")
    if scalar.method != "standard" or np.any(image.clip <= 0) or np.any(image.std <= 0) or np.any(scalar.std <= 0):
        raise ValueError("Unsupported or invalid saved normalization")
    return image, scalar


def check_input_spec(frame: pd.DataFrame, spec: dict) -> None:
    """Require the published representation and material/content definitions."""
    for name, expected in spec["metadata"].items():
        if name not in frame or set(frame[name].astype(str)) != {str(expected)}:
            raise ValueError(f"Input specification mismatch: {name}")
    if not set(frame.content_id.astype(str)).issubset(set(spec["content_ids"])):
        raise ValueError("Unknown content: new data must use the published material/content definitions")


def apply_task_labels(frame: pd.DataFrame, saved: dict) -> pd.DataFrame:
    """Select the saved binary task and apply its diagnostic label mapping."""
    if saved.get("task") in {"taiwan_pairwise_binary", "adhd_pairwise_binary"}:
        mapping = {int(key): int(value) for key, value in saved["identity"]["group_to_target"].items()}
        result = frame.loc[frame.stratify_label.isin(mapping)].copy()
        result["label"] = result.stratify_label.map(mapping).astype(int)
    else:
        result = frame.copy()
    if result.empty:
        raise ValueError("No participants belong to this checkpoint's diagnostic task")
    return result


def load_archived_inputs(checkpoint: Path, compatibility: Path, manifest: Path,
                         mode: str = "reproduce") -> tuple[dict, pd.DataFrame, dict, list[int]]:
    """Check an archived fold and select reproduction or supplied-data subjects."""
    if mode not in {"reproduce", "new-data"}:
        raise ValueError("Unknown inference mode")
    proof = json.loads(compatibility.read_text())
    checksum = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if proof.get("status") != "verified_for_inference" or proof.get("checkpoint_sha256") != checksum:
        raise ValueError("Checkpoint and compatibility report do not match")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    identity = saved["identity"]
    if saved.get("fingerprint") != identity_digest(identity):
        raise ValueError("Checkpoint identity hash mismatch")
    if proof.get("model_settings") != identity["model"] or proof.get("normalization") != saved["normalization"]:
        raise ValueError("Checkpoint settings differ from compatibility report")
    if saved["normalization"] != json.loads((checkpoint.parent / "normalization.json").read_text()):
        raise ValueError("Checkpoint and fold normalization.json differ")
    normalization_stats(saved["normalization"])
    if proof.get("legacy_dataset_fingerprint") != identity.get("dataset_fingerprint"):
        raise ValueError("Checkpoint source cohort differs from compatibility report")
    dataset = proof.get("dataset")
    if dataset not in {"adhd", "dyslexia", "asd"}:
        raise ValueError("Unknown checkpoint dataset")
    frame = validate_manifest(manifest, dataset, require_study_cohort=mode == "reproduce")
    frame.attrs["manifest_path"] = str(manifest.resolve())
    fingerprint = dataset_fingerprint(frame)
    if mode == "reproduce" and proof.get("current_dataset_fingerprint") != fingerprint:
        raise ValueError("Manifest differs from the original verified cohort; use new-data for compatible supplied data")
    if mode == "new-data":
        spec_path = checkpoint.parent / "input_spec.json"
        if proof.get("input_spec_sha256") != hashlib.sha256(spec_path.read_bytes()).hexdigest():
            raise ValueError("Missing or mismatched published input specification")
        check_input_spec(frame, json.loads(spec_path.read_text()))
    if saved.get("task") in {"taiwan_pairwise_binary", "adhd_pairwise_binary"} and dataset != "adhd":
        raise ValueError("ADHD subtype checkpoint requires ADHD data")
    split = identity.get("split", identity)
    if proof.get("fold") != int(split["fold"]) or proof.get("n_test_participants") != len(split["test_ids"]):
        raise ValueError("Compatibility report describes another fold")
    frame = apply_task_labels(frame, saved)
    frame.attrs["dataset_fingerprint"] = fingerprint
    ids = ([int(value) for value in split["test_ids"]] if mode == "reproduce"
           else sorted(frame.subject_id.astype(int).unique().tolist()))
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(set(frame.subject_id.astype(int))):
        raise ValueError("Invalid or missing requested participants")
    return saved, frame, proof, ids


def check_prediction_provenance(predictions: Path, checkpoint: Path, frame: pd.DataFrame,
                                mode: str, fold: int) -> None:
    """Bind regenerated predictions to the exact weights, inputs and execution mode."""
    path = predictions.parent / "provenance.json"
    if mode == "reproduce" and not path.exists():
        return  # Original training predictions are still checked numerically by XAI.
    proof = json.loads(path.read_text())
    expected = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "dataset_fingerprint": frame.attrs["dataset_fingerprint"], "fold": fold, "mode": mode,
                "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest()}
    for name, value in expected.items():
        # Older reproduction exports predate CSV hashing; XAI still checks their predictions numerically.
        if mode == "reproduce" and name == "predictions_sha256" and name not in proof:
            continue
        if proof.get(name, "reproduce" if name == "mode" else None) != value:
            raise ValueError(f"Prediction provenance mismatch: {name}")
