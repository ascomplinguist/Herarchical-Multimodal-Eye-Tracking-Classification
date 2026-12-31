"""Training and evaluation for subject-level binary classification."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .cv import FoldSplit
from .data import ImageStats, ScalarStats, SubjectDataset, TensorCache, fit_fold_stats, make_loader
from .models import ModelConfig, UnifiedSubjectModel, make_optimizer


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters and classification threshold."""

    epochs: int = 30
    patience: int = 7
    batch_size: int = 7
    backbone_lr: float = 1e-5
    heads_lr: float = 1e-4
    weight_decay: float = 1e-4
    percentile: float = 99.0
    threshold: float = 0.5
    num_workers: int = 0
    seed: int = 42


def write_json(path: Path, value) -> None:
    """Write a JSON result atomically through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    os.replace(temp, path)


def require_compatible_checkpoint(checkpoint: dict, fingerprint: str) -> None:
    """Reject a checkpoint whose experiment fingerprint differs."""
    if checkpoint.get("fingerprint") != fingerprint:
        raise ValueError("Checkpoint fingerprint is incompatible")


def _is_better_loss(auroc, loss, best_loss, auroc_at_best_loss, tolerance=1e-12):
    """Prefer lower validation loss, breaking ties by AUROC."""
    return loss < best_loss - tolerance or (
        abs(loss - best_loss) <= tolerance and auroc > auroc_at_best_loss + tolerance
    )


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Replace a CSV result through a temporary file."""
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def _seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    """Calculate subject-level binary metrics at a probability threshold."""
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "loss": float("nan"),
        "auroc": float(roc_auc_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "sensitivity": float(recall_score(labels, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(labels, predicted, zero_division=0)),
    }


def _move(batch: dict, device: torch.device) -> dict:
    """Move tensor fields in a batch to the selected device."""
    return {
        key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()
    }


def _epoch(model, loader, criterion, device, optimizer=None, threshold=0.5):
    """Run one training or evaluation epoch and return metrics and predictions."""
    training = optimizer is not None
    model.train(training)
    total_loss = count = 0
    labels, probabilities, subjects, attention_rows = [], [], [], []
    for raw in loader:
        batch = _move(raw, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            if "packed_images" in batch:
                logits, weights = model.forward_packed(
                    batch["packed_images"],
                    batch["packed_scalars"],
                    batch["observation_group_index"],
                    batch["group_subject_index"],
                    batch["group_position"],
                    batch["num_subjects"],
                    batch["max_groups"],
                )
            else:
                logits, weights = model(
                    batch["images"], batch["scalars"], batch["segment_mask"], batch["group_mask"]
                )
            loss = criterion(logits, batch["labels"])
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.item()) * len(logits)
        count += len(logits)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        labels.extend(batch["labels"].detach().cpu().numpy().tolist())
        probabilities.extend(probs.tolist())
        ids = batch["subject_ids"].detach().cpu().numpy().tolist()
        subjects.extend(ids)
        weight_values = weights.detach().cpu().numpy()
        for row_index, subject_id in enumerate(ids):
            for content_index, content_id in enumerate(raw["content_ids"][row_index]):
                attention_rows.append(
                    {
                        "subject_id": int(subject_id),
                        "content_id": content_id,
                        "weight": float(weight_values[row_index, content_index]),
                    }
                )
    result = metrics(np.asarray(labels, int), np.asarray(probabilities), threshold)
    result["loss"] = total_loss / max(count, 1)
    predictions = pd.DataFrame(
        {"subject_id": subjects, "label": labels, "probability": probabilities}
    )
    return result, predictions, pd.DataFrame(attention_rows)


def _stats_dict(image: ImageStats, scalar: ScalarStats):
    """Serialize fitted map and scalar statistics."""
    result = {
        "image_clip": image.clip.tolist(),
        "image_mean": image.mean.tolist(),
        "image_std": image.std.tolist(),
        "scalar_mean": scalar.mean.tolist(),
        "scalar_std": scalar.std.tolist(),
        "scalar_scaling": scalar.method,
    }
    return result


def prepare_fold_data(
    frame: pd.DataFrame,
    split: FoldSplit,
    cache: TensorCache,
    percentile: float,
    batch_size: int,
    num_workers: int,
    seed: int,
    map_channels: str,
):
    """Fit training-fold normalization and build train/validation/test loaders."""
    image, scalar = fit_fold_stats(frame, split.train_ids, cache, percentile)
    roles = (
        ("train", split.train_ids),
        ("validation", split.validation_ids),
        ("test", split.test_ids),
    )
    datasets = {
        role: SubjectDataset(frame, ids, cache, image, scalar, map_channels=map_channels)
        for role, ids in roles
    }
    loaders = {
        role: make_loader(dataset, batch_size, role == "train", num_workers, seed)
        for role, dataset in datasets.items()
    }
    return image, scalar, loaders


def run_fold(
    frame: pd.DataFrame,
    cache: TensorCache,
    split: FoldSplit,
    device: torch.device,
    output: Path,
    model_config: ModelConfig,
    train_config: TrainingConfig,
    resume: bool = True,
):
    """Fit normalization on training participants and run one model fold."""
    fold_dir = output / f"fold_{split.fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    _seed(train_config.seed + split.fold)
    image_stats, scalar_stats, loaders = prepare_fold_data(
        frame,
        split,
        cache,
        train_config.percentile,
        train_config.batch_size,
        train_config.num_workers,
        train_config.seed + split.fold,
        model_config.map_channels,
    )
    model = UnifiedSubjectModel(model_config).to(device)
    optimizer = make_optimizer(
        model, train_config.backbone_lr, train_config.heads_lr, train_config.weight_decay
    )
    train_labels = (
        frame[frame.subject_id.isin(split.train_ids)][["subject_id", "label"]]
        .drop_duplicates()
        .label
    )
    negatives, positives = int((train_labels == 0).sum()), int((train_labels == 1).sum())
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negatives / positives, device=device)
    )
    compatible_training = {
        key: value
        for key, value in asdict(train_config).items()
        if key not in {"epochs", "patience"}
    }
    identity = {
        "dataset_fingerprint": frame.attrs["dataset_fingerprint"],
        "model": model_config.serializable(),
        "training": compatible_training,
        "checkpoint_monitor": "validation_loss_then_auroc",
        "fold": split.fold,
        "train_ids": split.train_ids.tolist(),
        "validation_ids": split.validation_ids.tolist(),
        "test_ids": split.test_ids.tolist(),
    }
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    last_path, best_path = fold_dir / "last_checkpoint.pt", fold_dir / "best_checkpoint.pt"
    history = []
    start_epoch = 0
    best_loss = float("inf")
    best_auroc_at_best_loss = -float("inf")
    best_epoch = -1
    stale = 0
    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        require_compatible_checkpoint(checkpoint, fingerprint)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
        best_epoch, stale = checkpoint["best_epoch"], checkpoint["stale"]
        best_loss = checkpoint["best_loss"]
        best_auroc_at_best_loss = checkpoint["best_auroc_at_best_loss"]
        saved = torch.load(best_path, map_location="cpu", weights_only=False)
        require_compatible_checkpoint(saved, fingerprint)
        if saved["epoch"] != best_epoch:
            raise ValueError("Best checkpoint epoch differs from resume state")
    write_json(fold_dir / "normalization.json", _stats_dict(image_stats, scalar_stats))
    for epoch in range(start_epoch, train_config.epochs):
        if stale >= train_config.patience:
            break
        train_metrics, _, _ = _epoch(
            model, loaders["train"], criterion, device, optimizer, threshold=train_config.threshold
        )
        validation_metrics, _, _ = _epoch(
            model, loaders["validation"], criterion, device, threshold=train_config.threshold
        )
        row = {
            "epoch": epoch,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"validation_{k}": v for k, v in validation_metrics.items()},
        }
        history.append(row)
        _write_csv(fold_dir / "history.csv", pd.DataFrame(history))
        validation_auroc, validation_loss = validation_metrics["auroc"], validation_metrics["loss"]
        if not np.isfinite([validation_auroc, validation_loss]).all():
            raise ValueError("Non-finite validation checkpoint metrics")
        improved = _is_better_loss(
            validation_auroc, validation_loss, best_loss, best_auroc_at_best_loss
        )
        if improved:
            best_loss, best_auroc_at_best_loss = validation_loss, validation_auroc
            best_epoch, stale = epoch, 0
            payload = {
                "fingerprint": fingerprint,
                "model": model.state_dict(),
                "epoch": epoch,
                "monitor": "validation_loss_then_auroc",
                "validation_auroc": validation_auroc,
                "validation_loss": validation_loss,
                "normalization": _stats_dict(image_stats, scalar_stats),
                "identity": identity,
            }
            torch.save(payload, best_path)
        else:
            stale += 1
        torch.save(
            {
                "fingerprint": fingerprint,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "history": history,
                "best_loss": best_loss,
                "best_auroc_at_best_loss": best_auroc_at_best_loss,
                "best_epoch": best_epoch,
                "stale": stale,
                "identity": identity,
            },
            last_path,
        )
    if best_epoch < 0:
        raise ValueError("No validation-loss checkpoint available")
    write_json(
        fold_dir / "checkpoint_selection.json",
        {"primary_monitor": "loss", "early_stopping_monitor": "loss", "best_epoch": best_epoch},
    )
    return _evaluate_checkpoint(
        model,
        loaders,
        criterion,
        device,
        fold_dir,
        best_path,
        split.fold,
        model_config,
        train_config,
    )


def _evaluate_checkpoint(
    model, loaders, criterion, device, fold_dir, best_path, fold_number, model_config, train_config
):
    """Evaluate a selected checkpoint on held-out participants."""
    fold_dir.mkdir(parents=True, exist_ok=True)
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    best_epoch = int(best["epoch"])
    threshold = train_config.threshold
    threshold_info = {
        "mode": "fixed",
        "threshold": threshold,
        "best_epoch": best_epoch,
        "source": "configured fixed threshold",
    }
    write_json(fold_dir / "threshold.json", threshold_info)
    test_metrics, predictions, attention = _epoch(
        model, loaders["test"], criterion, device, threshold=threshold
    )
    predictions["threshold"] = threshold
    predictions["fold"] = fold_number
    predictions["predicted"] = (predictions.probability >= threshold).astype(int)
    _write_csv(fold_dir / "test_predictions.csv", predictions)
    attention["fold"] = fold_number
    _write_csv(fold_dir / "attention_weights.csv", attention)
    result = {
        "fold": fold_number,
        "best_epoch": best_epoch,
        "threshold": threshold,
        **{f"test_{key}": value for key, value in test_metrics.items()},
    }
    write_json(fold_dir / "metrics.json", result)
    return result, predictions
