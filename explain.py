"""Run reading-model joint IG, stimulus overlays and paired event removal."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from explain.context import load_context
from explain.ig import SubjectIG
from explain.overlay import run_overlay
from explain.removal import run_removal
from modeling.data import collate_subjects_packed
from preprocessing.asd_schema import scalar_features


def _write_json(path: Path, value: dict) -> None:
    """Write JSON, rejecting non-finite values."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _group(label: int, predicted: int) -> str:
    """Return TN, TP, FP or FN from the label and predicted class."""
    return ("TP" if predicted else "FN") if label else ("FP" if predicted else "TN")


def _ordered_index(frame: pd.DataFrame, subject_id: int) -> pd.DataFrame:
    """Map packed image indices to content and recording IDs."""
    rows = frame.loc[frame.subject_id == subject_id]
    ordered = pd.concat(
        [group.sort_values("segment_index") for _, group in rows.groupby("content_id", sort=True)],
        ignore_index=True,
    )
    result = ordered[
        ["subject_id", "content_id", "observation_id", "segment_index", "resolved_tensor_path"]
    ].copy()
    result.insert(0, "packed_index", np.arange(len(result)))
    return result


def run_ig(args: argparse.Namespace) -> dict:
    """Compute joint map/scalar IG and save per-participant results.

    Increase integration intervals until the completeness tolerance is met
    or the configured limit is reached.
    """
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if args.steps < 1 or args.max_steps < args.steps or args.chunk_size < 1 or args.atol < 0:
        raise ValueError("Invalid IG intervals, chunk size or completeness tolerance")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    device = torch.device("cuda" if args.device == "cuda" else "cpu")
    context = load_context(
        args.checkpoint,
        args.manifest,
        args.predictions,
        device,
        compatibility=args.compatibility,
        experiment=args.experiment,
        prediction_tolerance=args.prediction_atol,
        mode=args.mode,
    )
    if context.frame.dataset.iloc[0] == "asd":
        raise ValueError("The manuscript did not conduct joint IG on ASD")
    available = set(context.dataset.subject_ids)
    if args.subjects is not None and (
        len(args.subjects) != len(set(args.subjects)) or not set(args.subjects).issubset(available)
    ):
        raise ValueError(
            "Selected subjects must be unique participants available in the selected mode"
        )
    selected = sorted(args.subjects) if args.subjects else sorted(available)
    if not selected:
        raise ValueError("No subjects selected")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_rows, content_rows = [], []
    # Publish the output directory only after all participants finish.
    with tempfile.TemporaryDirectory(
        prefix=f".{args.output.name}_", dir=args.output.parent
    ) as temporary:
        staging = Path(temporary)
        for subject_id in selected:
            item = context.dataset[context.dataset.subject_ids.index(subject_id)]
            batch = collate_subjects_packed([item])
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            engine = SubjectIG(context.model, batch, args.chunk_size)
            # Check the reference prediction before attributing it.
            with torch.no_grad():
                logit = float(engine.score(engine.features, engine.scalars))
                probability = float(torch.sigmoid(torch.tensor(logit)))
            reference = context.predictions.loc[subject_id]
            threshold = float(reference.threshold)
            predicted = int(probability >= threshold)
            error = abs(probability - float(reference.probability))
            if (
                int(reference.label) != int(item["label"])
                or int(reference.predicted) != predicted
                or error > args.prediction_atol
            ):
                raise ValueError(
                    f"Subject {subject_id}: original prediction mismatch ({error:.7g})"
                )
            index = _ordered_index(context.frame, subject_id)
            if len(index) != len(engine.images):
                raise ValueError(f"Subject {subject_id}: packed index differs from manifest")
            # Keep subgroups fixed to the reference classification.
            report = {
                "subject_id": subject_id,
                "fold": context.fold,
                "label": int(item["label"]),
                "predicted": predicted,
                "group": _group(int(item["label"]), predicted),
                "probability": probability,
                "probability_error": error,
                "threshold": threshold,
                "segments": len(index),
                "contents": int(index.content_id.nunique()),
            }
            folder = staging / f"subject_{subject_id}"
            folder.mkdir()
            index.to_csv(folder / "segment_index.csv", index=False)
            if not args.verify_only:
                # Transform raw-zero maps with saved normalization; scalars use
                # zero in standardized space.
                blank = torch.as_tensor(
                    -context.image_stats.mean / context.image_stats.std, device=device
                )[:, None, None]
                steps = args.steps
                while True:
                    image_ig, scalar_ig, completeness = engine.joint_ig(blank, steps)
                    converged = bool(
                        np.isfinite(completeness["residual"])
                        and abs(completeness["residual"]) <= args.atol
                    )
                    if converged or steps >= args.max_steps:
                        break
                    steps = min(steps * 2, args.max_steps)
                image_values = image_ig.detach().cpu().numpy()
                scalar_values = scalar_ig.detach().cpu().numpy()
                if not np.isfinite(image_values).all() or not np.isfinite(scalar_values).all():
                    raise ValueError(f"Subject {subject_id}: non-finite IG")
                np.savez_compressed(
                    folder / "joint_ig.npz", image_ig=image_values, scalar_ig=scalar_values
                )
                completeness.update(converged=converged, absolute_tolerance=args.atol)
                _write_json(folder / "ig_completeness.json", completeness)
                report.update(
                    ig_steps=steps, ig_residual=completeness["residual"], ig_converged=converged
                )
                feature_names = list(scalar_features(context.frame))
                # Sum each map/feature within content, retaining signs.
                for content_id, local in index.groupby("content_id", sort=True):
                    positions = local.packed_index.to_numpy(dtype=int)
                    for channel in range(3):
                        values = image_values[positions, channel]
                        content_rows.append(
                            {
                                "subject_id": subject_id,
                                "fold": context.fold,
                                "group": report["group"],
                                "content_id": str(content_id),
                                "component": f"map{channel + 1}",
                                "signed_sum": float(values.sum(dtype=np.float64)),
                            }
                        )
                    for feature, name in enumerate(feature_names):
                        content_rows.append(
                            {
                                "subject_id": subject_id,
                                "fold": context.fold,
                                "group": report["group"],
                                "content_id": str(content_id),
                                "component": name,
                                "signed_sum": float(
                                    scalar_values[positions, feature].sum(dtype=np.float64)
                                ),
                            }
                        )
            summary_rows.append(report)
            context.dataset.cache.items.clear()
            print(
                f"Fold {context.fold}, subject {subject_id}: {report['group']}, probability error={error:.3g}",
                flush=True,
            )
        pd.DataFrame(summary_rows).to_csv(staging / "subject_summary.csv", index=False)
        if content_rows:
            table = pd.DataFrame(content_rows)
            table.to_csv(staging / "content_signed_ig.csv", index=False)
            table.groupby(
                ["subject_id", "fold", "group", "component"], as_index=False
            ).signed_sum.mean().to_csv(staging / "subject_mean_content_signed_ig.csv", index=False)
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != context.checkpoint_sha256:
            raise ValueError("Checkpoint changed during IG calculation")
        metadata = {
            "status": "complete",
            "method": "joint_integrated_gradients",
            "checkpoint": str(context.checkpoint_path),
            "checkpoint_sha256": context.checkpoint_sha256,
            "manifest": str(args.manifest.resolve()),
            "predictions": str(args.predictions.resolve()),
            "compatibility": str(args.compatibility.resolve()) if args.compatibility else None,
            "experiment": str(args.experiment.resolve()) if args.experiment else None,
            "fold": context.fold,
            "subjects": selected,
            "mode": context.mode,
            "dataset_fingerprint": context.frame.attrs["dataset_fingerprint"],
            "complete_test_fold": context.mode == "reproduce" and set(selected) == available,
            "verify_only": args.verify_only,
            "initial_intervals": args.steps,
            "maximum_intervals": args.max_steps,
            "completeness_absolute_tolerance": args.atol,
            "prediction_absolute_tolerance": args.prediction_atol,
            "map_baseline": "raw zero transformed by saved fold normalization",
            "scalar_baseline": "zero in standardized space",
            "target": "participant_positive_class_logit",
        }
        _write_json(staging / "run_config.json", metadata)
        staging.rename(args.output)
    return metadata


def parser() -> argparse.ArgumentParser:
    """Define the IG, removal and overlay commands."""
    command = argparse.ArgumentParser(description=__doc__)
    sub = command.add_subparsers(dest="command", required=True)

    ig = sub.add_parser("ig", help="Compute joint IG for held-out participants")
    ig.add_argument(
        "--mode",
        choices=("reproduce", "new-data"),
        default="reproduce",
        help="Original test fold or compatible labeled supplied data",
    )
    ig.add_argument("--checkpoint", type=Path, required=True)
    ig.add_argument("--manifest", type=Path, required=True)
    ig.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Same-fold test_predictions.csv: saved by training or regenerated from archived weights",
    )
    source = ig.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--compatibility", type=Path, help="Verified report for an archived checkpoint"
    )
    source.add_argument(
        "--experiment", type=Path, help="Experiment directory for a new-package checkpoint"
    )
    ig.add_argument("--output", type=Path, required=True)
    ig.add_argument("--subjects", nargs="+", type=int, help="Optional held-out participant IDs")
    ig.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    # Integration tolerance is an absolute residual in logit units.
    ig.add_argument("--chunk-size", type=int, default=4)
    ig.add_argument("--steps", type=int, default=64)
    ig.add_argument("--max-steps", type=int, default=1024)
    ig.add_argument("--atol", type=float, default=0.01)
    ig.add_argument("--prediction-atol", type=float, default=5e-4)
    ig.add_argument(
        "--verify-only", action="store_true", help="Check reloaded predictions without computing IG"
    )

    removal = sub.add_parser("removal", help="Count-matched reading-event removal")
    # Raw source: ADHD fixation CSV or ETDD70 directory.
    for name in ("checkpoint", "manifest", "predictions", "source", "output"):
        removal.add_argument(f"--{name}", type=Path, required=True)
    removal.add_argument("--mode", choices=("reproduce", "new-data"), default="reproduce")
    removal_source = removal.add_mutually_exclusive_group(required=True)
    removal_source.add_argument("--compatibility", type=Path)
    removal_source.add_argument("--experiment", type=Path)
    removal.add_argument("--subjects", nargs="+", type=int)
    removal.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    removal.add_argument("--chunk-size", type=int, default=4)
    # Match target/control event counts within each repetition.
    removal.add_argument("--events-per-trial", type=int, default=3)
    removal.add_argument("--repetitions", type=int, default=30)
    removal.add_argument("--seed", type=int, default=42)

    overlay = sub.add_parser(
        "overlay", help="Place actual inputs and saved signed IG on stimulus images"
    )
    overlay.add_argument("--ig-runs", nargs="+", type=Path, required=True)
    overlay.add_argument(
        "--stimuli",
        type=Path,
        required=True,
        help="Original stimulus image directory (searched recursively)",
    )
    overlay.add_argument(
        "--page-map",
        type=Path,
        help="CSV with subject_id,observation_id,page; required for ambiguous ADHD pages",
    )
    overlay.add_argument("--output", type=Path, required=True)
    return command


def main(argv: list[str] | None = None) -> None:
    """Run the requested explanation stage."""
    args = parser().parse_args(argv)
    torch.set_num_threads(2)
    if args.command == "ig":
        result = run_ig(args)
        print(
            json.dumps(
                {key: result[key] for key in ("status", "fold", "subjects", "verify_only")},
                indent=2,
            )
        )
    elif args.command == "removal":
        result = run_removal(args)
        print(json.dumps({key: result[key] for key in ("status", "fold", "subjects")}, indent=2))
    elif args.command == "overlay":
        print(json.dumps(run_overlay(args), indent=2))


if __name__ == "__main__":
    main()
