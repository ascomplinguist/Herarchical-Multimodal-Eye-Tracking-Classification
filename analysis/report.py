"""Conditional bootstrap, paired AUROC and held-out probability diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


METRICS = ("auroc", "balanced_accuracy", "sensitivity", "specificity", "f1")
TASK_SEED_INDEX = {"dyslexia": 0, "merged": 0, "control-vs-c": 1,
                   "control-vs-i": 2, "asd": 1}


def _prediction_file(root: Path, fold: int) -> Path:
    """Find one fold's saved test predictions in a supported output layout."""
    paths = [root / f"fold_{fold}" / "by_loss" / "test_predictions.csv",
             root / f"fold_{fold}" / "test_predictions.csv"]
    for path in paths:
        if path.is_file():
            return path
    raise ValueError(f"Missing prediction file for fold {fold} under {root}")


def _load(root: Path) -> tuple[list[pd.DataFrame], list[dict]]:
    """Validate five-fold subject predictions and their original threshold."""
    pieces, sources = [], []
    for fold in range(5):
        path = _prediction_file(root, fold)
        frame = pd.read_csv(path).sort_values("subject_id").reset_index(drop=True)
        if "probability" not in frame and "probability_Positive" in frame:
            frame["probability"] = frame.probability_Positive
        required = {"subject_id", "label", "probability", "predicted"}
        if not required.issubset(frame) or frame.subject_id.duplicated().any():
            raise ValueError(f"Invalid prediction rows: {path}")
        if (not np.isfinite(frame.probability).all() or not frame.probability.between(0, 1).all() or
                not frame.label.isin([0, 1]).all() or set(frame.label) != {0, 1}):
            raise ValueError(f"Invalid probability or class balance: {path}")
        if "threshold" in frame and not np.allclose(frame.threshold, .5):
            raise ValueError("Manuscript reporting requires threshold 0.5")
        if not np.array_equal(frame.predicted.astype(int), (frame.probability >= .5).astype(int)):
            raise ValueError(f"Saved predictions differ from threshold 0.5: {path}")
        if "fold" in frame and not frame.fold.eq(fold).all():
            raise ValueError(f"Wrong fold label: {path}")
        frame["fold"] = fold
        pieces.append(frame)
        sources.append({"fold": fold, "path": str(path.resolve()),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    pooled = pd.concat(pieces)
    if pooled.subject_id.duplicated().any():
        raise ValueError("A participant occurs in more than one test fold")
    return pieces, sources


def _metrics(y: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Calculate five binary metrics at the fixed 0.5 threshold."""
    positive, negative = probability[y == 1], probability[y == 0]
    tp, tn = int((positive >= .5).sum()), int((negative < .5).sum())
    fp, fn = len(negative) - tn, len(positive) - tp
    sensitivity, specificity = tp / len(positive), tn / len(negative)
    return np.array([roc_auc_score(y, probability), (sensitivity + specificity) / 2,
                     sensitivity, specificity, 2 * tp / (2 * tp + fp + fn)], float)


def _bootstrap(pos: np.ndarray, neg: np.ndarray, pos_index: np.ndarray,
               neg_index: np.ndarray) -> np.ndarray:
    """Recalculate metrics under fixed-count class-stratified resampling."""
    p, n = pos[pos_index], neg[neg_index]
    auc = ((p[:, :, None] > n[:, None, :]) + .5 * (p[:, :, None] == n[:, None, :])).mean(axis=(1, 2))
    tp, tn = (p >= .5).sum(axis=1), (n < .5).sum(axis=1)
    sensitivity, specificity = tp / p.shape[1], tn / n.shape[1]
    return np.column_stack([auc, (sensitivity + specificity) / 2, sensitivity, specificity,
                            2 * tp / (2 * tp + n.shape[1] - tn + p.shape[1] - tp)])


def run(args: argparse.Namespace) -> dict:
    """Summarize fixed models with shared fold/class bootstrap draws."""
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repeats < 1 or not args.models:
        raise ValueError("Provide models and positive bootstrap repetitions")
    specs = dict(item.split("=", 1) for item in args.models)
    if len(specs) != len(args.models) or args.reference not in specs:
        raise ValueError("Use distinct NAME=DIR models and a valid reference name")
    loaded = {name: _load(Path(directory)) for name, directory in specs.items()}
    reference = loaded[args.reference][0]
    rosters = [piece[["subject_id", "label"]].to_numpy() for piece in reference]
    for name, (pieces, _) in loaded.items():
        for fold, piece in enumerate(pieces):
            if not np.array_equal(piece[["subject_id", "label"]].to_numpy(), rosters[fold]):
                raise ValueError(f"Different test participants or labels: {name}, fold {fold}")
    draws = {}
    for fold, piece in enumerate(reference):
        npos, nneg = int(piece.label.sum()), int((piece.label == 0).sum())
        rng = np.random.default_rng(np.random.SeedSequence(
            [args.seed, TASK_SEED_INDEX[args.task], fold]))
        draws[fold] = (rng.integers(npos, size=(args.repeats, npos)),
                       rng.integers(nneg, size=(args.repeats, nneg)))
    point_rows, interval_rows, probability_rows, bootstrap_means = [], [], [], {}
    for name, (pieces, sources) in loaded.items():
        observed = []
        resampled = np.zeros((args.repeats, len(METRICS)))
        for fold, piece in enumerate(pieces):
            y = piece.label.to_numpy(int)
            probability = piece.probability.to_numpy(float)
            values = _metrics(y, probability)
            observed.append(values)
            point_rows.append({"model": name, "fold": fold, "n": len(piece),
                               **dict(zip(METRICS, values))})
            probability_rows.append({"model": name, "fold": fold, "n": len(piece),
                                     "brier": brier_score_loss(y, probability),
                                     "log_loss": log_loss(y, probability, labels=[0, 1])})
            resampled += _bootstrap(probability[y == 1], probability[y == 0], *draws[fold]) / 5
        observed = np.stack(observed)
        bootstrap_means[name] = resampled
        bounds = np.quantile(resampled, [.025, .975], axis=0)
        for i, metric in enumerate(METRICS):
            interval_rows.append({"model": name, "metric": metric, "mean": observed[:, i].mean(),
                                  "sd": observed[:, i].std(ddof=1), "ci_low": bounds[0, i],
                                  "ci_high": bounds[1, i]})
    comparison_rows = []
    for name, values in bootstrap_means.items():
        if name == args.reference:
            continue
        difference = bootstrap_means[args.reference][:, 0] - values[:, 0]
        point = (np.mean([row["auroc"] for row in point_rows if row["model"] == args.reference]) -
                 np.mean([row["auroc"] for row in point_rows if row["model"] == name]))
        low, high = np.quantile(difference, [.025, .975])
        comparison_rows.append({"reference": args.reference, "comparison": name,
                                "delta_auroc": point, "ci_low": low, "ci_high": high})
    pooled = pd.concat(reference, ignore_index=True)
    bins = np.minimum(np.searchsorted(np.linspace(0, 1, 6), pooled.probability,
                                      side="right") - 1, 4)
    calibration = []
    for index in range(5):
        subset = pooled[bins == index]
        calibration.append({"bin": index + 1, "lower": index / 5, "upper": (index + 1) / 5,
                            "n": len(subset), "mean_probability": subset.probability.mean(),
                            "observed_fraction": subset.label.mean()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{args.output.name}_", dir=args.output.parent) as temporary:
        staging = Path(temporary)
        pd.DataFrame(point_rows).to_csv(staging / "fold_metrics.csv", index=False)
        pd.DataFrame(interval_rows).to_csv(staging / "conditional_intervals.csv", index=False)
        pd.DataFrame(comparison_rows).to_csv(staging / "paired_auroc.csv", index=False)
        probabilities = pd.DataFrame(probability_rows)
        probabilities.to_csv(staging / "probability_fold_metrics.csv", index=False)
        probability_summary = probabilities.groupby("model")[["brier", "log_loss"]].agg(["mean", "std"])
        probability_summary.columns = [f"{metric}_{stat}" for metric, stat in probability_summary.columns]
        probability_summary.reset_index().to_csv(staging / "probability_summary.csv", index=False)
        pd.DataFrame(calibration).to_csv(staging / "calibration_bins.csv", index=False)
        (staging / "run_config.json").write_text(json.dumps({"seed": args.seed,
            "task": args.task, "task_seed_index": TASK_SEED_INDEX[args.task],
            "bootstrap_repeats": args.repeats, "reference": args.reference, "model_sources": {
                name: sources for name, (_, sources) in loaded.items()}, "threshold": .5,
            "interval": "conditional class-stratified participant percentile; no retraining or multiplicity correction",
            "calibration": "pooled once-per-participant held-out predictions; no recalibration"}, indent=2) + "\n")
        staging.rename(args.output)
    return {"models": list(specs), "participants": len(pooled), "repeats": args.repeats}


def parser() -> argparse.ArgumentParser:
    """Define the public reporting command options."""
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--models", nargs="+", required=True, help="NAME=directory containing fold_0..fold_4")
    command.add_argument("--task", choices=tuple(TASK_SEED_INDEX), required=True)
    command.add_argument("--reference", required=True, help="Reference model, usually Multimodal")
    command.add_argument("--repeats", type=int, default=10000)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--output", type=Path, required=True)
    return command


def main() -> None:
    """Create the model comparison and probability report."""
    print(json.dumps(run(parser().parse_args()), indent=2))


if __name__ == "__main__":
    main()
