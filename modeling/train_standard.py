"""Train the unified subject-level model with five-fold cyclic CV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from .cv import load_splits, make_splits
from .data import TensorCache, validate_manifest
from .models import ModelConfig
from .scalar_scaling import configure_scalar_scaling
from preprocessing.map_schema import frame_channels
from .training import TrainingConfig, metrics, run_fold, write_json


def parser(dataset_choices=("adhd", "dyslexia", "asd")) -> argparse.ArgumentParser:
    """Define data, CNN, and evaluation arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    # Input and output
    p.add_argument(
        "--dataset",
        choices=dataset_choices,
        required=True,
        help="Dataset identifier expected in the manifest",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Preprocessing manifest.csv with participant labels and tensor paths",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Parent directory for experiment results",
    )
    p.add_argument(
        "--experiment-name",
        default="unified_subject_cv",
        help="Subdirectory name for this experiment",
    )

    # Representation and hierarchy
    p.add_argument(
        "--map-channels",
        choices=("all", "c1", "c2", "c3", "c1,c2", "c1,c3", "c2,c3"),
        default="all",
        help="Use all three maps or selected map channels; c1=map1, c2=map2, c3=map3",
    )
    p.add_argument(
        "--input-mode",
        choices=("multimodal", "image", "scalar"),
        default="multimodal",
        help="Use maps and scalars, maps only, or scalars only",
    )
    p.add_argument(
        "--scalar-hidden-dim", type=int, default=16, help="Width of the 12-feature scalar encoder"
    )
    p.add_argument(
        "--observation-dim", type=int, default=128, help="Width of each fused recording vector"
    )
    p.add_argument(
        "--attention-dim",
        type=int,
        default=32,
        help="Hidden width of gated attention over contents",
    )
    p.add_argument(
        "--classifier-hidden-dim",
        type=int,
        default=0,
        help="Subject classifier hidden width; 0 uses a linear head",
    )
    p.add_argument(
        "--cnn-width",
        type=int,
        default=32,
        help="First CNN stage channels; later stages use 2x, 4x, 4x",
    )
    p.add_argument(
        "--dropout",
        type=float,
        default=0.5,
        help="Dropout probability in encoder fusion and classifier",
    )

    # Optimization
    p.add_argument("--epochs", type=int, default=30, help="Maximum training epochs per fold")
    p.add_argument(
        "--patience",
        type=int,
        default=7,
        help="Consecutive epochs without validation-loss improvement before stopping",
    )
    p.add_argument("--batch-size", type=int, default=7, help="Participants per training batch")
    p.add_argument(
        "--backbone-lr", type=float, default=1e-5, help="Learning rate for the CNN map encoder"
    )
    p.add_argument(
        "--heads-lr",
        type=float,
        default=1e-4,
        help="Learning rate for scalar, fusion, attention and classifier layers",
    )
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")

    # Evaluation
    p.add_argument(
        "--percentile",
        type=float,
        default=99.0,
        help="Training-fold percentile for clipping positive map pixels",
    )

    # Execution
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    p.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device; auto uses CUDA when available",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for splits and training")
    p.add_argument(
        "--fold", type=int, choices=range(5), help="Run only this test fold; omit to run all five"
    )
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="Start this run without restoring a saved last checkpoint",
    )

    p.add_argument(
        "--splits-file", type=Path, help="Reuse saved participant train/validation/test roles"
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Validate inputs and save splits without fitting",
    )
    return p


def main(argv=None) -> None:
    """Validate settings, prepare folds and train or inspect the selected model."""
    p = parser()
    args = p.parse_args(argv)
    positive = (
        "epochs",
        "patience",
        "batch_size",
        "backbone_lr",
        "heads_lr",
        "scalar_hidden_dim",
        "observation_dim",
        "attention_dim",
        "cnn_width",
    )
    if any(getattr(args, name) <= 0 for name in positive):
        p.error("dimensions, epochs, patience, batch size, and learning rates must be positive")
    if args.input_mode == "scalar" and args.map_channels != "all":
        p.error("--map-channels requires image or multimodal input")
    if args.classifier_hidden_dim < 0:
        p.error("--classifier-hidden-dim must be nonnegative")
    if not 0 <= args.dropout < 1 or not 0 < args.percentile <= 100:
        p.error("invalid dropout or percentile")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    frame = validate_manifest(args.manifest, args.dataset)
    splits = make_splits(frame, seed=args.seed)
    if args.splits_file:
        splits = load_splits(args.splits_file, frame)
    frame = configure_scalar_scaling(frame)
    selected = splits if args.fold is None else [splits[args.fold]]
    model_config = ModelConfig(
        input_mode=args.input_mode,
        scalar_hidden_dim=args.scalar_hidden_dim,
        observation_dim=args.observation_dim,
        attention_dim=args.attention_dim,
        cnn_width=args.cnn_width,
        dropout=args.dropout,
        image_channels=(
            len(args.map_channels.split(","))
            if args.map_channels != "all"
            else frame_channels(frame)
        ),
        map_channels=args.map_channels,
        classifier_hidden_dim=args.classifier_hidden_dim,
    )
    train_config = TrainingConfig(
        args.epochs,
        args.patience,
        args.batch_size,
        args.backbone_lr,
        args.heads_lr,
        args.weight_decay,
        args.percentile,
        0.5,
        args.num_workers,
        args.seed,
    )
    experiment = (args.output_dir / args.experiment_name).resolve()
    experiment.mkdir(parents=True, exist_ok=True)
    previous_arguments = experiment / "arguments.json"
    if previous_arguments.exists() and not args.no_resume:
        previous = json.loads(previous_arguments.read_text())
        if (
            previous.get("map_channels", "all") != args.map_channels
            or previous.get("classifier_hidden_dim", 0) != args.classifier_hidden_dim
            or previous.get("aggregation", "gated_attention") != "gated_attention"
            or "dual_checkpoints" in previous
            or "checkpoint_monitor" in previous
            or previous.get("sequence_manifest")
        ):
            p.error("Checkpoint saving/monitor policy changed; use a new --experiment-name")
    write_json(experiment / "arguments.json", vars(args))
    write_json(
        experiment / "dataset.json",
        {
            "manifest": str(args.manifest.resolve()),
            "fingerprint": frame.attrs["dataset_fingerprint"],
        },
    )
    write_json(
        experiment / "splits.json",
        {
            "seed": args.seed,
            "folds": [
                {
                    "fold": s.fold,
                    "train_ids": s.train_ids.tolist(),
                    "validation_ids": s.validation_ids.tolist(),
                    "test_ids": s.test_ids.tolist(),
                }
                for s in splits
            ],
        },
    )
    write_json(
        experiment / "quality_policy.json",
        {
            "enabled": False,
            "policy": None,
            "scalar_scaling": "standard",
            "subjects": int(frame.subject_id.nunique()),
            "segments": len(frame),
        },
    )
    if args.prepare_only:
        print(
            f"Prepared {experiment}: {frame.subject_id.nunique()} subjects, {len(frame)} segments",
            flush=True,
        )
        return
    cache = TensorCache()
    results = []
    predictions = []
    for split in selected:
        print(f"Starting {args.dataset} fold {split.fold} on {device}", flush=True)
        result, prediction = run_fold(
            frame, cache, split, device, experiment, model_config, train_config, not args.no_resume
        )
        results.append(result)
        predictions.append(prediction)
    fold_metrics = pd.DataFrame(results).sort_values("fold")
    fold_metrics.to_csv(experiment / "fold_metrics.csv", index=False)
    oof = pd.concat(predictions).sort_values("subject_id")
    oof.to_csv(experiment / "oof_predictions.csv", index=False)
    pooled = (
        metrics(
            oof.label.to_numpy(int), oof.probability.to_numpy(float), oof.threshold.to_numpy(float)
        )
        if len(selected) == 5
        else None
    )
    summary = {
        "completed_folds": fold_metrics.fold.astype(int).tolist(),
        "fold_mean": fold_metrics.select_dtypes("number")
        .drop(columns=["fold", "best_epoch"], errors="ignore")
        .mean()
        .to_dict(),
        "pooled_oof": pooled,
    }
    write_json(experiment / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
