"""Create paired actual-input and signed-IG panels on known stimuli."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _stimulus_lookup(root: Path, dataset: str) -> dict[tuple[str, int], Path]:
    """Match original stimulus filenames to content/page and validate screen size."""
    if not root.is_dir():
        raise ValueError("--stimuli must be a directory of original stimulus images")
    if dataset not in {"adhd", "dyslexia"}:
        raise ValueError("Stimulus lookup supports reading datasets only")
    result = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if dataset == "dyslexia":
            match = re.fullmatch(r"s7_stimuli_(t[145])\.(?:jpg|jpeg|png)", path.name, re.IGNORECASE)
            if not match:
                continue
            key = (match.group(1).upper(), 1)
            expected_size = (1680, 1050)
        else:
            match = re.fullmatch(r"emrlab_i(\d+)t\d+p(\d+)l(\d+)\.png", path.name, re.IGNORECASE)
            if not match:
                continue
            content, page, line = map(int, match.groups())
            if line != 1 or page not in (1, 2):
                raise ValueError(f"Unsupported ADHD stimulus layout: {path}")
            key = (str(content), page)
            expected_size = (1024, 768)
        if key in result:
            raise ValueError(f"Duplicate stimulus for content/page {key}: {result[key]} and {path}")
        with Image.open(path) as image:
            if image.size != expected_size:
                raise ValueError(f"{path}: expected stimulus size {expected_size}, got {image.size}")
        result[key] = path
    if not result:
        raise ValueError(f"No matching {dataset} stimulus images under {root}")
    return result


def _page(record, dataset: str, pages: pd.DataFrame | None) -> int:
    """Resolve a recording's page without guessing ambiguous single-page ADHD data."""
    if pages is not None:
        match = pages.loc[(pages.subject_id == int(record.subject_id)) &
                          (pages.observation_id.astype(str) == str(record.observation_id))]
        if len(match) != 1:
            raise ValueError(f"Page mapping missing or duplicated for {record.subject_id}/{record.observation_id}")
        return int(match.iloc[0].page)
    if dataset == "dyslexia":
        return 1
    if int(record.segment_count) == 2 and int(record.segment_index) in (0, 1):
        return int(record.segment_index) + 1
    raise ValueError("Single-page ADHD recording requires an explicit --page-map")


def _limit(values: list[np.ndarray], absolute: bool = False) -> float:
    """Choose a common nonzero 99th-percentile display range."""
    selected = np.concatenate([np.abs(value).ravel() if absolute else value.ravel() for value in values])
    selected = selected[np.isfinite(selected) & (selected > 1e-10)]
    return float(np.percentile(selected, 99)) if len(selected) else 1.0


def run_overlay(args) -> dict:
    """Overlay verified input maps and signed IG on their matching stimuli.

       Validate completed IG runs and recording-to-page identity before grouping
       by content, page and prediction outcome. Average within each participant
       first, then across participants; save paired panels and their provenance.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Check the output, stimulus directory and optional page map before loading IG.
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.ig_runs:
        raise ValueError("At least one IG run is required")
    if not args.stimuli.is_dir():
        raise ValueError("--stimuli must be a directory of original stimulus images")
    pages = pd.read_csv(args.page_map) if args.page_map else None
    if pages is not None and (not {"subject_id", "observation_id", "page"}.issubset(pages) or
                              pages.duplicated(["subject_id", "observation_id"]).any()):
        raise ValueError("Page map needs unique subject_id,observation_id,page rows")
    # Keep every participant separate until the within-participant reduction below.
    accum: dict[tuple, dict] = {}
    provenance = []
    seen = set()
    dataset_name = None
    run_mode = None
    for run in args.ig_runs:
        # Reject incomplete runs or a checkpoint changed after IG was computed.
        config = json.loads((run / "run_config.json").read_text())
        if config.get("status") != "complete" or config.get("verify_only"):
            raise ValueError(f"IG run is incomplete: {run}")
        mode = config.get("mode", "reproduce")
        if run_mode is not None and mode != run_mode:
            raise ValueError("Do not combine reproduce and new-data IG runs in one overlay")
        run_mode = mode
        checkpoint = Path(config["checkpoint"])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != config["checkpoint_sha256"]:
            raise ValueError(f"IG checkpoint changed: {checkpoint}")
        normalization = json.loads((checkpoint.parent / "normalization.json").read_text())
        clips = np.asarray(normalization["image_clip"], dtype=np.float32).reshape(3, 1, 1)
        manifest = pd.read_csv(config["manifest"])
        dataset = str(manifest.dataset.iloc[0])
        if dataset not in {"adhd", "dyslexia"} or (dataset_name is not None and dataset != dataset_name):
            raise ValueError("Overlay runs must belong to one reading dataset")
        dataset_name = dataset
        table = pd.read_csv(run / "subject_summary.csv")
        for row in table.itertuples():
            # A participant must appear in only one supplied test-fold result.
            key = (int(row.fold), int(row.subject_id))
            if key in seen:
                raise ValueError(f"Duplicated fold/participant: {key}")
            seen.add(key)
            folder = run / f"subject_{row.subject_id}"
            completeness = json.loads((folder / "ig_completeness.json").read_text())
            if not completeness.get("converged"):
                raise ValueError(f"Unconverged IG cannot be plotted without review: {folder}")
            with np.load(folder / "joint_ig.npz") as payload:
                attribution = payload["image_ig"].copy()
            index = pd.read_csv(folder / "segment_index.csv")
            if len(index) != len(attribution) or index.packed_index.tolist() != list(range(len(index))):
                raise ValueError("IG arrays and segment index differ")
            for record in index.itertuples():
                # Match each IG signed map to its manifest recording and unchanged map tensor.
                current = manifest.loc[(manifest.subject_id == int(row.subject_id)) &
                                       (manifest.observation_id.astype(str) == str(record.observation_id))]
                if len(current) != 1 or str(current.iloc[0].content_id) != str(record.content_id):
                    raise ValueError("IG recording and source manifest differ")
                path = Path(record.resolved_tensor_path)
                with np.load(path) as payload:
                    image = payload["image"]
                from modeling.data import tensor_sha256
                if tensor_sha256(image) != current.iloc[0].tensor_sha256:
                    raise ValueError(f"Map checksum differs: {path}")
                # Resolve the true stimulus page before putting the record in a group.
                page = _page(current.iloc[0], dataset, pages)
                group_key = (str(record.content_id), page, str(row.group), int(row.subject_id))
                slot = accum.setdefault(group_key, {"inputs": [], "ig": []})
                slot["inputs"].append(np.minimum(image, clips).astype(np.float64))
                slot["ig"].append(attribution[int(record.packed_index)].astype(np.float64))
        provenance.append({"run": str(run.resolve()), "checkpoint_sha256": config["checkpoint_sha256"],
                           "n_subjects": len(table)})
    # Reduce multiple records from one participant/page before taking group means.
    grouped: dict[tuple, dict] = {}
    for (content, page, group, subject), values in accum.items():
        key = (content, page, group)
        slot = grouped.setdefault(key, {"inputs": [], "ig": [], "subjects": []})
        slot["inputs"].append(np.mean(values["inputs"], axis=0))
        # Dyslexia sums corresponding IG before averaging participants; ADHD page IG is unchanged.
        slot["ig"].append(np.sum(values["ig"], axis=0) if dataset_name == "dyslexia" else np.mean(values["ig"], axis=0))
        slot["subjects"].append(subject)
    stimuli = _stimulus_lookup(args.stimuli, dataset_name)
    required_pages = {(content, page) for content, page, _ in grouped}
    missing = required_pages - set(stimuli)
    if missing:
        raise ValueError(f"Missing stimulus images for IG content/pages: {sorted(missing)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Fix display ranges per content so panels can be compared within that content.
    content_limits = {}
    for content in {key[0] for key in grouped}:
        selected = [value for (c, _, _), value in grouped.items() if c == content]
        inputs = [np.mean(value["inputs"], axis=0) for value in selected]
        attributions = [np.mean(value["ig"], axis=0) for value in selected]
        content_limits[content] = ([_limit([value[channel] for value in inputs]) for channel in range(3)],
                                   _limit(attributions, absolute=True))
    with tempfile.TemporaryDirectory(prefix=f".{args.output.name}_", dir=args.output.parent) as temporary:
        # Build the complete result in staging; publish only after all figures succeed.
        staging = Path(temporary)
        figures = staging / "figures"
        figures.mkdir()
        rows = []
        for (content, page), background_path in sorted(stimuli.items()):
            # Every IG content/page must have an image; unused images are skipped.
            present = {group: grouped[(content, page, group)] for group in ("TN", "TP", "FP", "FN")
                       if (content, page, group) in grouped}
            if not present:
                continue
            with Image.open(background_path) as source:
                background = np.asarray(source.convert("RGB"))
            means = {group: {"input": np.mean(value["inputs"], axis=0),
                             "ig": np.mean(value["ig"], axis=0)} for group, value in present.items()}
            input_limits, ig_limit = content_limits[content]
            labels = [group for group in ("TN", "TP", "FP", "FN") if group in present]
            fig, axes = plt.subplots(3, 2 * len(labels), figsize=(6 * len(labels), 9), squeeze=False,
                                     layout="constrained")
            for col, group in enumerate(labels):
                # Each map row has actual input on the left and signed IG on the right.
                for channel in range(3):
                    for side in range(2):
                        ax = axes[channel, 2 * col + side]
                        ax.imshow(background)
                        data = means[group]["input" if side == 0 else "ig"][channel]
                        if side == 0:
                            color = plt.get_cmap("Greys")(np.clip(data / input_limits[channel], 0, 1))
                            color[..., 3] = np.clip(data / input_limits[channel], 0, .8)
                        else:
                            color = plt.get_cmap("RdBu_r")((np.clip(data / ig_limit, -1, 1) + 1) / 2)
                            color[..., 3] = .75 * (np.abs(data) > 1e-10)
                        ax.imshow(Image.fromarray((color * 255).astype(np.uint8)).resize(
                            (background.shape[1], background.shape[0]), Image.Resampling.BILINEAR))
                        ax.set_title(f"{group} (n={len(present[group]['subjects'])})\n"
                                     f"map{channel + 1} · {'input' if side == 0 else 'signed IG'}",
                                     fontsize=9)
                        ax.axis("off")
            destination = figures / f"content_{content}_page_{page}.png"
            fig.savefig(destination, dpi=300)
            plt.close(fig)
            # Save numerical group means separately from the display-scaled PNG.
            np.savez_compressed(staging / f"content_{content}_page_{page}_means.npz",
                                **{f"{group}_{kind}": means[group][kind].astype(np.float32)
                                   for group in labels for kind in ("input", "ig")})
            rows.append({"content_id": content, "page": page, "stimulus": str(background_path.resolve()),
                         "stimulus_sha256": hashlib.sha256(background_path.read_bytes()).hexdigest(),
                         "groups": "|".join(labels), "ig_display_limit": ig_limit,
                         **{f"map{channel + 1}_input_display_limit": input_limits[channel] for channel in range(3)}})
        if not rows:
            raise ValueError("No stimulus images match saved IG content/pages")
        # Record color limits, plotted participants, and source files for audit.
        pd.DataFrame(rows).to_csv(staging / "display_scales.csv", index=False)
        pd.DataFrame([{"content_id": c, "page": p, "group": g, "subject_id": sid}
                      for (c, p, g), value in grouped.items() for sid in value["subjects"]]).to_csv(
                          staging / "membership.csv", index=False)
        (staging / "run_config.json").write_text(json.dumps({"status": "complete", "dataset": dataset_name, "mode": run_mode,
            "ig_runs": provenance, "stimulus_directory": str(args.stimuli.resolve()),
            "stimulus_lookup": "original dataset filenames; recursive directory search",
            "page_map": str(args.page_map.resolve()) if args.page_map else None,
            "display_only": True}, indent=2) + "\n")
        staging.rename(args.output)
    return {"status": "complete", "figures": len(rows), "participants": len(seen)}
