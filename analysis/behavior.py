"""Exploratory reading-event proportions using training-fold thresholds."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from explain.events import extract_events, raw_observations
from modeling.cv import load_splits
from modeling.data import validate_manifest


MEASURES = ("long_fixation", "long_same_line_right", "long_same_line_left", "cross_line_left")


def _thresholds(frame: pd.DataFrame, splits: list, events: dict) -> pd.DataFrame:
    """Estimate each fold/content unit median from pooled training events only."""
    rows = []
    for split in splits:
        for content, records in frame.loc[frame.subject_id.isin(split.train_ids)].groupby("content_id"):
            pool = {0: [], 1: [], 2: []}
            for record in records.itertuples():
                key = (int(record.subject_id), str(record.observation_id))
                if key not in events:
                    raise ValueError(f"Raw recording missing: {key}")
                extracted = events[key]
                pool[0].extend(event.duration_ms for event in extracted[0])
                for channel in (1, 2):
                    pool[channel].extend(event.length for event in extracted[channel]
                                         if event.relation == "same")
            for channel, values in pool.items():
                rows.append({"fold": split.fold, "content_id": str(content),
                             "channel": channel, "threshold": float(np.median(values)) if values else np.nan,
                             "n_training_events": len(values)})
    return pd.DataFrame(rows)


def _measurement(target: int, denominator: int, known: int | None = None,
                 direction_total: int | None = None) -> dict:
    """Keep zero event counts but mark undefined proportions as missing."""
    return {"target_count": target, "denominator_count": denominator,
            "proportion": target / denominator if denominator else np.nan,
            "line_known_count": known, "direction_total_count": direction_total,
            "line_availability": known / direction_total if direction_total else np.nan}


def _content_metrics(records: list[dict], thresholds: dict, fold: int, content: str) -> dict:
    """Count valid events across all recordings in one participant/content."""
    pools = {0: [], 1: [], 2: []}
    for record in records:
        for channel, values in record.items():
            pools[channel].extend(values)
    fix, right, left = (pools[channel] for channel in (0, 1, 2))
    right_same = [event for event in right if event.relation == "same"]
    left_same = [event for event in left if event.relation == "same"]
    result = {}
    for measure, channel, eligible, values in (
        ("long_fixation", 0, fix, [event.duration_ms for event in fix]),
        ("long_same_line_right", 1, right_same, [event.length for event in right_same]),
        ("long_same_line_left", 2, left_same, [event.length for event in left_same]),
    ):
        threshold = thresholds.get((fold, content, channel), np.nan)
        if eligible and not np.isfinite(threshold):
            raise ValueError(f"No training threshold for {fold}, {content}, channel {channel}")
        count = sum(value > threshold for value in values)
        direction = {1: right, 2: left}.get(channel)
        known = sum(event.relation != "unknown" for event in direction) if direction is not None else None
        result[measure] = _measurement(count, len(eligible), known,
                                       len(direction) if direction is not None else None)
    result["cross_line_left"] = _measurement(
        sum(event.relation == "cross" for event in left), len(left),
        sum(event.relation != "unknown" for event in left), len(left))
    return result


def run(args: argparse.Namespace) -> dict:
    """Produce participant/content unit, participant, and diagnostic-group summaries."""
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.dataset not in {"adhd", "dyslexia"}:
        raise ValueError("Behavioral analysis is available for ADHD and Dyslexia")
    frame = validate_manifest(args.manifest, args.dataset)
    splits = load_splits(args.splits, frame)
    raw = raw_observations(args.dataset, args.source, args.width, args.height)
    expected = {(int(row.subject_id), str(row.observation_id)) for row in frame.itertuples()}
    if not expected.issubset(raw):
        raise ValueError(f"Missing raw recordings: {sorted(expected - raw)[:5]}")
    events = {key: extract_events(raw[key], -1, with_masks=False) for key in expected}
    thresholds = _thresholds(frame, splits, events)
    lookup = {(int(row.fold), str(row.content_id), int(row.channel)): float(row.threshold)
              for row in thresholds.itertuples()}
    test_fold = {int(subject): split.fold for split in splits for subject in split.test_ids}
    rows = []
    for (subject, content), records in frame.groupby(["subject_id", "content_id"], sort=True):
        fold = test_fold[int(subject)]
        event_records = [events[(int(record.subject_id), str(record.observation_id))]
                         for record in records.itertuples()]
        observed = _content_metrics(event_records, lookup, fold, str(content))
        for measure, values in observed.items():
            rows.append({"subject_id": int(subject), "fold": fold, "content_id": str(content),
                         "stratify_label": int(records.stratify_label.iloc[0]),
                         "measure": measure, **values})
    content_table = pd.DataFrame(rows)
    participant_rows = []
    for (subject, measure), part in content_table.groupby(["subject_id", "measure"], sort=True):
        subset = part.loc[part.denominator_count > 0]
        directional = part.loc[part.direction_total_count.fillna(0) > 0]
        participant_rows.append({"subject_id": subject, "fold": int(part.fold.iloc[0]),
            "stratify_label": int(part.stratify_label.iloc[0]), "measure": measure,
            "n_available_contents": len(subset), "n_line_available_contents": len(directional),
            "proportion": subset.proportion.mean() if len(subset) else np.nan,
            "target_count": subset.target_count.mean() if len(subset) else np.nan,
            "denominator_count": subset.denominator_count.mean() if len(subset) else np.nan,
            "line_availability": directional.line_availability.mean() if len(directional) else np.nan,
            "line_known_count": directional.line_known_count.mean() if len(directional) else np.nan,
            "direction_total_count": directional.direction_total_count.mean() if len(directional) else np.nan})
    participant_table = pd.DataFrame(participant_rows)
    if args.dataset == "adhd":
        labels = {1: "Control", 2: "ADHD-C", 3: "ADHD-I"}
        extra = participant_table.loc[participant_table.stratify_label.isin([2, 3])].copy()
        extra["group"] = "Merged ADHD"
        participant_table["group"] = participant_table.stratify_label.map(labels)
        grouped = pd.concat([participant_table, extra], ignore_index=True)
    else:
        participant_table["group"] = participant_table.stratify_label.map({0: "Non-dyslexia", 1: "Dyslexia"})
        grouped = participant_table
    numeric = ["proportion", "target_count", "denominator_count", "line_availability",
               "line_known_count", "direction_total_count", "n_available_contents", "n_line_available_contents"]
    summary_rows = []
    if args.dataset == "adhd":
        for (group, measure), part in grouped.groupby(["group", "measure"], sort=False):
            entry = {"group": group, "measure": measure, "n_participants": part.subject_id.nunique()}
            for metric in numeric:
                values = part[metric].dropna()
                entry.update({f"{metric}_mean": values.mean(), f"{metric}_sd": values.std(ddof=1),
                              f"{metric}_n": len(values)})
            summary_rows.append(entry)
    else:
        # Dyslexia contents are separate T1/T4/T5 tasks; do not average tasks.
        for (group, content, measure), part in content_table.assign(
                group=lambda x: x.stratify_label.map({0: "Non-dyslexia", 1: "Dyslexia"})).groupby(
                ["group", "content_id", "measure"], sort=False):
            entry = {"group": group, "content_id": content, "measure": measure,
                     "n_participants": part.subject_id.nunique()}
            for metric in numeric[:6]:
                values = part[metric].dropna()
                entry.update({f"{metric}_mean": values.mean(), f"{metric}_sd": values.std(ddof=1),
                              f"{metric}_n": len(values)})
            summary_rows.append(entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{args.output.name}_", dir=args.output.parent) as temporary:
        staging = Path(temporary)
        thresholds.to_csv(staging / "training_thresholds.csv", index=False)
        content_table.to_csv(staging / "participant_content.csv", index=False)
        participant_table.to_csv(staging / "participant_summary.csv", index=False)
        pd.DataFrame(summary_rows).to_csv(staging / "group_summary.csv", index=False)
        (staging / "run_config.json").write_text(json.dumps({"dataset": args.dataset,
            "source": str(args.source.resolve()), "manifest": str(args.manifest.resolve()),
            "splits": str(args.splits.resolve()), "thresholds": "training fold/content medians",
            "aggregation": "per participant/content, then equal available-content mean; no pooled-event proportions"},
            indent=2) + "\n")
        staging.rename(args.output)
    return {"participants": frame.subject_id.nunique(), "contents": len(content_table) // 4}


def parser() -> argparse.ArgumentParser:
    """Define source, manifest, split, and output arguments."""
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--dataset", choices=("adhd", "dyslexia"), required=True)
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--manifest", type=Path, required=True)
    command.add_argument("--splits", type=Path, required=True, help="Merged ADHD splits for ADHD")
    command.add_argument("--width", type=float)
    command.add_argument("--height", type=float)
    command.add_argument("--output", type=Path, required=True)
    return command


def main() -> None:
    """Run the exploratory behavioral summary command."""
    print(json.dumps(run(parser().parse_args()), indent=2))


if __name__ == "__main__":
    main()
