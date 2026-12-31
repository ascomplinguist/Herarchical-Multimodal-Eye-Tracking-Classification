"""Run manuscript model training on manifests produced by preprocess.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from modeling.data import validate_manifest
from modeling.profiles import PROFILES, profile_for


INPUTS = {
    "multimodal": ("multimodal", "all"),
    "maps-only": ("image", "all"),
    "scalars-only": ("scalar", "all"),
    "map1": ("image", "c1"),
    "map2": ("image", "c2"),
    "map3": ("image", "c3"),
}
PAIRWISE = {"control-vs-c", "control-vs-i"}


def parser() -> argparse.ArgumentParser:
    """Build the public train and split command interface."""
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train one of the six manuscript input conditions")
    train.add_argument("--task", choices=tuple(PROFILES), required=True)
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--input", choices=tuple(INPUTS), default="multimodal")
    train.add_argument("--splits", type=Path, help="Reuse a saved full-cohort split")
    train.add_argument("--source", type=Path, help="Authorized ADHD event CSV for pairwise jitter")
    train.add_argument("--stimuli", type=Path, help="Authorized ADHD stimulus PNG directory")
    train.add_argument("--name", help="Experiment name under the output directory")
    train.add_argument("--fold", type=int, choices=range(5))
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument("--prepare-only", action="store_true")
    train.add_argument("--dry-run", action="store_true")
    train.add_argument("--epochs", type=int, help="Short smoke runs only; changes manuscript settings")
    train.add_argument("--patience", type=int, help="Short smoke runs only; changes manuscript settings")
    split = commands.add_parser("splits", help="Write the shared subject-level five folds")
    split.add_argument("--dataset", choices=("adhd", "dyslexia", "asd"), required=True)
    split.add_argument("--manifest", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=42)
    return p


def training_command(args: argparse.Namespace) -> list[str]:
    """Compose a fully specified research training command."""
    config = profile_for(args.task)
    pairwise = args.task in PAIRWISE
    expected_dataset = config.pop("dataset")
    if config.pop("checkpoint_monitor") != "loss":
        raise ValueError("All manuscript tasks require a validation-loss checkpoint")
    if config.pop("aggregation") != "gated_attention":
        raise ValueError("All manuscript tasks require gated attention")
    frame = validate_manifest(args.manifest, expected_dataset)
    expected_name = f"{expected_dataset}_all_valid_horizontal_c3"
    if set(frame.representation_name) != {expected_name}:
        raise ValueError(f"Expected representation {expected_name}")
    if pairwise and (args.splits is None or args.source is None or args.stimuli is None):
        raise ValueError("ADHD subtype training requires --splits, --source and --stimuli")
    if args.splits is not None and not args.splits.is_file():
        raise FileNotFoundError(args.splits)
    if pairwise and (not args.source.is_file() or not args.stimuli.is_dir()):
        raise ValueError("ADHD source CSV and stimulus PNG directory must exist")
    mode, maps = INPUTS[args.input]
    module = "modeling.train_adhd_pairwise" if pairwise else "modeling.train_standard"
    flags = [sys.executable, "-m", module,
             "--manifest", str(args.manifest.resolve()),
             "--output-dir", str(args.output_dir.resolve()),
             "--experiment-name", args.name or f"{args.task}-{args.input}",
             "--input-mode", mode, "--map-channels", maps,
             "--device", args.device]
    if pairwise:
        flags += ["--task", args.task, "--splits-file", str(args.splits.resolve()),
                  "--source", str(args.source.resolve()),
                  "--stimuli", str(args.stimuli.resolve()),
                  "--sampling", "balanced-batch", "--class-weight", "none",
                  "--augmentation", "coordinate-jitter", "--augmentation-prob", "0.5",
                  "--jitter-sigma-px", "1", "--jitter-max-px", "2"]
    else:
        flags += ["--dataset", expected_dataset]
        if args.splits is not None:
            flags += ["--splits-file", str(args.splits.resolve())]
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.patience is not None:
        config["patience"] = args.patience
    for key, value in config.items():
        flags += ["--" + key.replace("_", "-"), str(value)]
    if args.fold is not None:
        flags += ["--fold", str(args.fold)]
    if args.prepare_only:
        flags += ["--prepare-only"]
    return flags


def save_splits(args: argparse.Namespace) -> None:
    """Save reproducible participant-disjoint folds without training."""
    from modeling.cv import make_splits

    if args.output.exists():
        raise FileExistsError(args.output)
    frame = validate_manifest(args.manifest, args.dataset)
    folds = make_splits(frame, seed=args.seed)
    payload = {"seed": args.seed, "dataset": args.dataset, "folds": [
        {"fold": fold.fold, "train_ids": fold.train_ids.tolist(),
         "validation_ids": fold.validation_ids.tolist(), "test_ids": fold.test_ids.tolist()}
        for fold in folds]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(args.output)


def main() -> None:
    """Validate inputs and run the requested public command."""
    args = parser().parse_args()
    if args.command == "splits":
        save_splits(args)
        return
    command = training_command(args)
    print(" ".join(command), flush=True)
    if not args.dry_run:
        # The public entry dispatches to the shared or subtype-specific trainer.
        if args.task in PAIRWISE:
            from modeling.train_adhd_pairwise import main as train_subtype
            train_subtype(command[3:])
        else:
            from modeling.train_standard import main as train_standard
            train_standard(command[3:])


if __name__ == "__main__":
    main()
