"""Train the manuscript's scalar-feature LR, SVM and RF baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modeling.cv import load_splits
from modeling.data import validate_manifest
from modeling.train_adhd_pairwise import task_definition
from .scalar_baselines import (DEFAULT_GRIDS, candidates, metrics, prediction_frame,
                          preprocessing, select_model, subject_features)


def _json(path: Path, value: dict) -> None:
    """Save a readable record of settings and selection."""
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def _task_frame(frame: pd.DataFrame, task: str, splits: list) -> tuple[pd.DataFrame, list]:
    """Apply ADHD subtype labels and retain original participant split roles."""
    if task not in {"control-vs-c", "control-vs-i"}:
        return frame, splits
    mapping, _ = task_definition(task)
    selected = frame.loc[frame.stratify_label.isin(mapping)].copy()
    selected["label"] = selected.stratify_label.map(mapping).astype(int)
    from modeling.cv import FoldSplit
    ids = set(selected.subject_id.astype(int))
    filtered = [FoldSplit(split.fold, *(np.asarray([int(value) for value in getattr(split, role)
                                                if int(value) in ids], dtype=np.int64)
                                         for role in ("train_ids", "validation_ids", "test_ids")))
                for split in splits]
    return selected, filtered


def run(args: argparse.Namespace) -> dict:
    """Fit candidates on training data, select by validation AUROC and test once."""
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.task in {"control-vs-c", "control-vs-i", "merged"} and args.dataset != "adhd":
        raise ValueError("ADHD task requires an ADHD manifest")
    if args.task == "binary" and args.dataset == "adhd":
        raise ValueError("Use --task merged for ADHD")
    frame = validate_manifest(args.manifest, args.dataset)
    original_splits = load_splits(args.splits, frame)
    frame, splits = _task_frame(frame, args.task, original_splits)
    subjects, matrix = subject_features(frame, "mean" if args.feature_mode == "mean" else "content")
    labels = subjects.label.astype(int)
    chosen_splits = [s for s in splits if args.fold is None or s.fold == args.fold]
    if not chosen_splits:
        raise ValueError("Requested fold absent")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fold_metrics = []
    with tempfile.TemporaryDirectory(prefix=f".{args.output.name}_", dir=args.output.parent) as temporary:
        staging = Path(temporary)
        matrix.to_csv(staging / "subject_features.csv")
        for model_name in args.models:
            for split in chosen_splits:
                folder = staging / model_name / f"fold_{split.fold}"
                folder.mkdir(parents=True)
                for role in ("train_ids", "validation_ids", "test_ids"):
                    if set(labels.loc[getattr(split, role)]) != {0, 1}:
                        raise ValueError(f"Fold {split.fold} {role} lacks a class")
                train, validation, test = (matrix.loc[getattr(split, role)] for role in
                                           ("train_ids", "validation_ids", "test_ids"))
                base, grid = candidates(model_name, DEFAULT_GRIDS[model_name], args.seed + split.fold,
                                        "none", args.n_jobs)
                fitted, index, search = select_model(base, grid, train, labels.loc[train.index],
                                                     validation, labels.loc[validation.index], "auroc")
                search.assign(selected=lambda x: x.candidate_id.eq(index)).to_csv(
                    folder / "validation_search.csv", index=False)
                joblib.dump(fitted, folder / "model.joblib")
                _json(folder / "preprocessing.json", preprocessing(fitted, matrix.columns))
                _json(folder / "best_params.json", {"parameters": grid[index], "candidate_id": index,
                       "selection_metric": "validation_auroc", "refit_train_validation": False})
                validation_pred, _ = prediction_frame(fitted, validation, labels.loc[validation.index],
                                                       ["Negative", "Positive"],
                                                       subjects.loc[validation.index, "stratify_label"], split.fold)
                test_pred, probabilities = prediction_frame(fitted, test, labels.loc[test.index],
                                                             ["Negative", "Positive"],
                                                             subjects.loc[test.index, "stratify_label"], split.fold)
                for prediction, destination in ((validation_pred, "validation_predictions.csv"),
                                                (test_pred, "test_predictions.csv")):
                    prediction["probability"] = prediction["probability_Positive"]
                    prediction["threshold"] = 0.5
                    prediction.to_csv(folder / destination, index=False)
                scores, _ = metrics(labels.loc[test.index].to_numpy(), probabilities)
                fold_metrics.append({"model": model_name, "feature_mode": args.feature_mode,
                                     "fold": split.fold, **{key: scores[key] for key in
                                     ("auroc", "balanced_accuracy", "sensitivity", "specificity", "f1")}})
                _json(folder / "fit_audit.json", {"train_ids": split.train_ids.tolist(),
                      "validation_ids": split.validation_ids.tolist(), "test_ids": split.test_ids.tolist(),
                      "refit_train_validation": False, "class_weight": None,
                      "source_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()})
                print(f"{model_name}, fold {split.fold}: test AUROC={scores['auroc']:.4f}", flush=True)
        table = pd.DataFrame(fold_metrics)
        table.to_csv(staging / "fold_metrics.csv", index=False)
        metric_names = ["auroc", "balanced_accuracy", "sensitivity", "specificity", "f1"]
        summary = table.groupby(["model", "feature_mode"])[metric_names].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summary.reset_index().to_csv(staging / "summary.csv", index=False)
        _json(staging / "run_config.json", {"dataset": args.dataset, "task": args.task,
              "feature_mode": args.feature_mode, "models": args.models, "folds": [s.fold for s in chosen_splits],
              "n_raw_features": matrix.shape[1], "seed": args.seed, "class_weight": None,
              "selection": "validation AUROC; first grid candidate breaks ties", "refit_train_validation": False})
        staging.rename(args.output)
    return {"folds": len(chosen_splits), "models": args.models, "features": matrix.shape[1]}


def parser() -> argparse.ArgumentParser:
    """Define the public baseline command arguments."""
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--dataset", choices=("dyslexia", "adhd", "asd"), required=True)
    command.add_argument("--task", choices=("binary", "merged", "control-vs-c", "control-vs-i"), required=True)
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--splits", type=Path, required=True)
    command.add_argument("--feature-mode", choices=("mean", "content"), required=True)
    command.add_argument("--models", nargs="+", choices=("lr", "svm", "rf"), default=["lr", "svm", "rf"])
    command.add_argument("--fold", type=int, choices=range(5))
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--n-jobs", type=int, default=1)
    command.add_argument("--output", type=Path, required=True)
    return command


def main() -> None:
    """Run scalar-feature baseline training from the command line."""
    args = parser().parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
