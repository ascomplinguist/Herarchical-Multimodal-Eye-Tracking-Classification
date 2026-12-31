"""Export one archived model's original-fold or supplied-data predictions for XAI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from checkpointing.checkpoint_runtime import load_archived_inputs, load_model, predict
from modeling.data import dataset_fingerprint, validate_manifest


def export_test_predictions(checkpoint: Path, compatibility: Path, manifest: Path,
                            output: Path, device_name: str = "cpu", mode: str = "reproduce") -> dict:
    """Export predictions with matching model/data provenance for either XAI mode."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    saved, frame, proof, ids = load_archived_inputs(checkpoint, compatibility, manifest, mode)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    model, channels = load_model(saved, device)
    predictions = predict(model, frame, ids, saved["normalization"], channels, device)
    predictions["threshold"] = 0.5
    predictions["predicted"] = (predictions.probability >= 0.5).astype(int)
    predictions["fold"] = int(proof["fold"])
    predictions["group"] = [(("TP" if pred else "FN") if label else ("FP" if pred else "TN"))
                             for label, pred in zip(predictions.label, predictions.predicted)]
    predictions = predictions[["subject_id", "label", "probability", "predicted", "threshold", "fold", "logit", "group"]]
    csv = predictions.to_csv(index=False)
    report = {"status": "regenerated_held_out_predictions" if mode == "reproduce" else "supplied_data_predictions",
              "mode": mode, "dataset": proof["dataset"], "fold": int(proof["fold"]),
              "n_participants": len(ids), "n_test_participants": len(ids) if mode == "reproduce" else None,
              "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "dataset_fingerprint": frame.attrs["dataset_fingerprint"],
              "predictions_sha256": hashlib.sha256(csv.encode()).hexdigest(), "threshold": 0.5,
              "note": "Predictions from the supplied fixed model; not an independent archived-prediction comparison."}
    output.mkdir(parents=True)
    (output / "test_predictions.csv").write_bytes(csv.encode("utf-8"))
    (output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    """Parse one archived fold and write its XAI-ready test predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="One archived fold's best_loss.pt")
    parser.add_argument("--compatibility", type=Path, required=True,
                        help="Matching verified legacy_compatibility.json")
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Compatible labeled manifest; original cohort required in reproduce mode")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--mode", choices=("reproduce", "new-data"), default="reproduce",
                        help="Original test fold or supplied compatible labeled participants")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(2)
    report = export_test_predictions(args.checkpoint, args.compatibility, args.manifest,
                                     args.output, args.device, args.mode)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
