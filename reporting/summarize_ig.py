"""Summarize reading-model joint IG using dataset-specific content aggregation."""

from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing import SCALAR_FEATURES
from preprocessing.output import staged_outputs
from . import TASKS, COMPONENTS


def load_inputs(specs):
    """Load ADHD inputs with one explicit TASK=PATH assignment per source."""
    from .common import load

    for spec in specs:
        if "=" not in spec:
            raise ValueError("Each ADHD input must use TASK=PATH")
        assigned, _ = spec.split("=", 1)
        if assigned not in TASKS:
            raise ValueError(f"Unknown ADHD task: {assigned}")
    return load(specs, "content_signed_ig.csv", require_assignment=True)


def summarize(frame):
    required = {"task", "subject_id", "group", "content_id", "component", "signed_sum"}
    if not required.issubset(frame):
        raise ValueError(f"Missing fields: {sorted(required - set(frame))}")
    frame = frame.copy()
    if frame[list(required)].isna().any().any():
        raise ValueError("Required fields contain missing values")
    for col in ["task", "subject_id", "group", "content_id", "component"]:
        frame[col] = frame[col].astype(str)
        if frame[col].str.strip().eq("").any():
            raise ValueError(f"Empty {col}")
    if not frame.task.isin(TASKS).all() or not frame.group.isin(["TN", "TP", "FP", "FN"]).all():
        raise ValueError("Unsupported task or prediction subgroup")
    frame["signed_sum"] = pd.to_numeric(frame.signed_sum, errors="raise")
    if not np.isfinite(frame.signed_sum).all():
        raise ValueError("Non-finite signed attribution")
    if frame.groupby(["task", "subject_id"]).group.nunique().gt(1).any():
        raise ValueError("A participant has conflicting prediction subgroups")
    if "fold" in frame:
        if (
            frame.fold.isna().any()
            or frame.groupby(["task", "subject_id"]).fold.nunique().gt(1).any()
        ):
            raise ValueError("Participant has missing or multiple test-fold assignments")
    keys = ["task", "subject_id", "content_id", "component"]
    if frame.duplicated(keys).any():
        raise ValueError(
            "Duplicate content/component rows; supply content sums, not recording rows"
        )
    aliases = {
        "c1": "Map1",
        "c2": "Map2",
        "c3": "Map3",
        "map1": "Map1",
        "map2": "Map2",
        "map3": "Map3",
        "scalar": "Scalar",
        **{x: x for x in COMPONENTS},
    }
    rows = []
    for (task, subject, content), data in frame.groupby(
        ["task", "subject_id", "content_id"], sort=True
    ):
        data = data.copy()
        components = set(data.component)
        featurewise = components.intersection(SCALAR_FEATURES)
        if featurewise:
            if featurewise != set(SCALAR_FEATURES) or components.intersection({"scalar", "Scalar"}):
                raise ValueError(
                    "Require all 12 scalar features exactly once, without an aggregate scalar row"
                )
            scalar = float(data.loc[data.component.isin(SCALAR_FEATURES), "signed_sum"].sum())
            data = data[~data.component.isin(SCALAR_FEATURES)].copy()
            data = pd.concat(
                [data, pd.DataFrame([{"component": "Scalar", "signed_sum": scalar}])],
                ignore_index=True,
            )
        data["component"] = data.component.map(aliases)
        if data.component.isna().any() or set(data.component) != set(COMPONENTS) or len(data) != 4:
            raise ValueError("Each content requires exactly Map1, Map2, Map3 and Scalar")
        group = frame.loc[(frame.task == task) & (frame.subject_id == subject), "group"].iloc[0]
        for entry in data.itertuples():
            rows.append(
                {
                    "task": task,
                    "subject_id": subject,
                    "group": group,
                    "content_id": content,
                    "component": entry.component,
                    "signed_sum": float(entry.signed_sum),
                }
            )
    content = pd.DataFrame(rows)
    if content.empty:
        raise ValueError("No content observations")
    people = content.groupby(["task", "subject_id", "group", "component"], as_index=False).agg(
        signed_sum=("signed_sum", "mean"), contents=("content_id", "nunique")
    )
    # Retain all prediction groups per participant; group summaries use TN/TP only.
    selected = people[people.group.isin(["TN", "TP"])]
    if selected.empty:
        raise ValueError("No TN or TP participants")
    groups = selected.groupby(["task", "group", "component"], as_index=False).agg(
        n=("subject_id", "nunique"),
        median_signed=("signed_sum", "median"),
        q1=("signed_sum", lambda x: x.quantile(0.25)),
        q3=("signed_sum", lambda x: x.quantile(0.75)),
    )
    table = groups.pivot(
        index=["task", "group"], columns="component", values="median_signed"
    ).reset_index()
    table = table.sort_values(
        ["task", "group"],
        key=lambda x: x.map({t: i for i, t in enumerate(TASKS)}) if x.name == "task" else x,
    )
    table["Model"] = table.task.map(TASKS)
    table = table.rename(columns={"group": "Subgroup"})[["Model", "Subgroup", *COMPONENTS]]
    return people, groups, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        help="ADHD: TASK=CSV/DIRECTORY; Dyslexia: CSV/DIRECTORY; discovers content_signed_ig.csv",
    )
    parser.add_argument("--dataset", choices=["adhd", "dyslexia"], default="adhd")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.dataset == "dyslexia":
        from . import dyslexia_ig

        data, sources = dyslexia_ig.load_inputs(args.input)
        people, groups, table = dyslexia_ig.summarize(data)
        table_name = "ig_median_summary.csv"
        aggregation = "Sum 12 scalar features within each reading task; keep T1/T4/T5 separate; TN/TP medians across participants. No cross-task averaging."
    else:
        data, sources = load_inputs(args.input)
        people, groups, table = summarize(data)
        table_name = "ig_median_summary.csv"
        aggregation = "Sum 12 scalar features within content; equal-content mean per participant; TN/TP medians. No absolute values or feature averaging."
    with staged_outputs(args.output) as (stage,):
        people.to_csv(stage / "participant_summary.csv", index=False)
        groups.to_csv(stage / "group_summary.csv", index=False)
        table.to_csv(stage / table_name, index=False, float_format="%.4f")
        metadata = {
            "dataset": args.dataset,
            "sources": sources,
            "aggregation": aggregation,
            "input_validation": "Schema, finite values, duplicate rows, subgroup/fold consistency and complete branches checked; no manuscript or reference-value comparison.",
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "outputs": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.glob("*.csv")
            },
        }
        (stage / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved participant/group summaries and {table_name} to {args.output}")


if __name__ == "__main__":
    main()
