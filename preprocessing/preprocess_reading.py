"""Preprocess ADHD and Dyslexia reading events into maps and scalar features.
   ASD viewing records use the separate sample-level pipeline in preprocess_asd.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import GAUSSIAN_SIGMA, OUT_SIZE, SCALAR_FEATURES, SCALAR_SCHEMA_VERSION, STRUCTURE_SCHEMA_VERSION
from .adapters.adhd import iter_observations as iter_adhd
from .adapters.dyslexia import iter_observations as iter_dyslexia
from .preprocess_asd import prepare_asd
from .representation_reading import build_representation, tensor_sha256
from .map_schema import metadata as map_metadata
from .output import staged_outputs
from .preview import save_map_previews


def prepare(
    dataset: str,
    source: Path,
    output: Path,
    save_previews: bool = False,
    screen_width: float | None = None,
    screen_height: float | None = None,
    representation_mode: str = "all_valid_horizontal_c3",
    overwrite: bool = False,
    require_study_cohort: bool = True,
) -> Path:
    """Build one map tensor and scalar vector per reading recording.
       ADHD and Dyslexia use their own raw-event adapters. Output is written to a new
       directory with a manifest, content index, event-quality counts and provenance;
       the returned path points to manifest.csv. ASD uses its separate sample-level
       pipeline. Only the three-channel map representation is accepted.
    """
    if overwrite:
        raise ValueError("Overwrite is not supported; choose a new output directory")
    if representation_mode != "all_valid_horizontal_c3":
        raise ValueError("Only the three-channel all_valid_horizontal_c3 representation is supported")
    if dataset == "asd":
        return prepare_asd(
            source, output, width=screen_width if screen_width is not None else 1280.,
            height=screen_height if screen_height is not None else 1024.,
            save_previews=save_previews,
        )
    # Both reading datasets use the shared three-map calculation and their own schema identifiers.
    schema_mode = f"{dataset}_{representation_mode}"
    schema = map_metadata(schema_mode)
    screen_width = screen_width if screen_width is not None else (1680.0 if dataset == "dyslexia" else 1024.0)
    screen_height = screen_height if screen_height is not None else (1050.0 if dataset == "dyslexia" else 768.0)
    if not np.isfinite([screen_width, screen_height]).all() or min(screen_width, screen_height) <= 0:
        raise ValueError("Screen dimensions must be finite and positive")
    source, output = source.resolve(), output.resolve()
    if dataset == "adhd":
        observations = iter_adhd(source, screen_width, screen_height)
        roi_definition = f"fixed_screen_{screen_width:g}x{screen_height:g}"
    elif dataset == "dyslexia":
        observations = iter_dyslexia(source, screen_width, screen_height, require_complete=require_study_cohort)
        roi_definition = f"fixed_screen_{screen_width:g}x{screen_height:g}"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    with staged_outputs(output) as (staging,):
        (staging / "tensors").mkdir()
        rows, qc_rows = [], []
        # Keep each tensor, scalar row and event-quality row under the same recording keys.
        for item in observations:
            image, scalars, qc = build_representation(item["fixations"], item["saccades"], item["bounds"], mode=schema_mode)
            stem = f"{dataset}_{item['subject_id']}_{item['observation_id']}"
            tensor_rel = Path("tensors") / f"{stem}.npz"
            np.savez_compressed(staging / tensor_rel, image=image)
            metadata = {key: item[key] for key in ("dataset", "subject_id", "observation_id", "content_id", "segment_index", "segment_count", "label", "stratify_label")}
            for key in ("trials_adjacent", "wno_continuous"):
                if key in item:
                    metadata[key] = item[key]
            rows.append({
                **metadata, "tensor_path": tensor_rel.as_posix(),
                "tensor_sha256": tensor_sha256(image),
                **schema,
                "scalar_schema_version": SCALAR_SCHEMA_VERSION,
                "structure_schema_version": STRUCTURE_SCHEMA_VERSION,
                "scalar_feature_order": "|".join(SCALAR_FEATURES),
                "gaussian_sigma_px": GAUSSIAN_SIGMA, "output_size": OUT_SIZE,
                "roi_definition": roi_definition, **scalars,
            })
            qc_rows.append({**metadata, **qc})
            if save_previews:
                save_map_previews(image, staging / "previews", stem)
        manifest = pd.DataFrame(rows).sort_values(["subject_id", "content_id", "segment_index"])
        qc_frame = pd.DataFrame(qc_rows).sort_values(["subject_id", "content_id", "segment_index"])
        actual = (manifest.subject_id.nunique(), len(manifest))
        if require_study_cohort and dataset == "dyslexia" and actual != (70, 210):
            raise ValueError(f"Expected subjects/observations=(70, 210), found {actual}")
        if dataset == "adhd" and actual[0] == 0:
            raise ValueError("ADHD must contain at least one subject")
        # Group recording rows by content and verify the declared page/task count.
        content_rows = []
        for (subject_id, content_id), segments in manifest.groupby(["subject_id", "content_id"], sort=True):
            segments = segments.sort_values("segment_index")
            declared = segments["segment_count"].unique()
            if len(declared) != 1 or int(declared[0]) != len(segments):
                raise ValueError(f"Inconsistent segment count for {(subject_id, content_id)}")
            content_rows.append({
                "dataset": dataset, "subject_id": subject_id, "content_id": content_id,
                "label": int(segments.label.iloc[0]), "stratify_label": int(segments.stratify_label.iloc[0]),
                "segment_count": len(segments),
                "observation_ids": "|".join(segments.observation_id.astype(str)),
                "tensor_paths": "|".join(segments.tensor_path.astype(str)),
            })
        contents = pd.DataFrame(content_rows).sort_values(["subject_id", "content_id"])
        expected_contents = (
            210
            if dataset == "dyslexia" and require_study_cohort
            else manifest[["subject_id", "content_id"]].drop_duplicates().shape[0]
        )
        if len(contents) != expected_contents:
            raise ValueError(f"Expected {expected_contents} subject-content rows, found {len(contents)}")
        manifest.to_csv(staging / "manifest.csv", index=False)
        contents.to_csv(staging / "contents.csv", index=False)
        qc_frame.to_csv(staging / "qc.csv", index=False)
        # Hash source files so provenance identifies the exact raw inputs used.
        digest = hashlib.sha256()
        source_files = ([source] if source.is_file() else sorted(
            [source / "dyslexia_class_label.csv", * (source / "data" / "data").glob("Subject_*.csv")]))
        for source_file in source_files:
            if source.is_dir():digest.update(source_file.relative_to(source).as_posix().encode())
            with source_file.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        provenance = {
            "source": str(source), "source_sha256": digest.hexdigest(),
            "generation": "raw_fixation_and_saccade_events_recomputed",
            **schema, "representation_mode": representation_mode,
            "scalar_feature_order": list(SCALAR_FEATURES),
            "screen_width": screen_width, "screen_height": screen_height,
            "source_files": [str(p) for p in source_files],
            "limitations": "Fixation exports may omit upstream invalid samples; no arbitrary gap threshold imposed.",
            "subjects": int(manifest.subject_id.nunique()), "observations": len(manifest),
        }
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=2))
        if dataset == "dyslexia":
            # Validate the complete staged dataset before submission.
            from .data import validate_manifest
            validate_manifest(staging / "manifest.csv", dataset, require_study_cohort=require_study_cohort)
    return output / "manifest.csv"


def build_parser() -> argparse.ArgumentParser:
    """Construct the legacy core preprocessing argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("adhd", "dyslexia", "asd"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--screen-width", type=float, help="Default: 1024")
    parser.add_argument("--screen-height", type=float, help="Default: 768")
    parser.add_argument("--save-previews", action="store_true", help="Save PNG map previews for visual inspection; model inputs remain the tensor files")
    return parser


def main() -> None:
    """Run the legacy core preprocessing entry point with parsed arguments."""
    parser = build_parser()
    args = parser.parse_args()
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (args.screen_width, args.screen_height)):
        parser.error("screen dimensions must be positive")
    manifest = prepare(
        args.dataset, args.source, args.out, args.save_previews,
        args.screen_width, args.screen_height,
    )
    print(manifest)


if __name__ == "__main__":
    main()
