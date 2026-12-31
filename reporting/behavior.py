"""Diagnostic-group behavior summaries from participant_content.csv event counts."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.output import staged_outputs
from .common import load, required, finite, unique, participant_labels, provenance


def summarize(frame, dataset):
    if dataset not in ["adhd", "dyslexia"]:
        raise ValueError("Unsupported dataset")
    fields = [
        "task",
        "subject_id",
        "content_id",
        "stratify_label",
        "measure",
        "target_count",
        "denominator_count",
    ]
    required(frame, fields)
    data = frame.copy()
    finite(data, ["stratify_label", "target_count", "denominator_count"])
    unique(data, ["task", "subject_id", "content_id", "measure"])
    participant_labels(data, "stratify_label")
    if data.task.nunique() != 1:
        raise ValueError(
            "Use one dataset/cohort per behavior report, not subtype prediction models"
        )
    labels = (
        {1: "Control", 2: "ADHD-C", 3: "ADHD-I"}
        if dataset == "adhd"
        else {0: "Non-dyslexia", 1: "Dyslexia"}
    )
    if not data.stratify_label.isin(labels).all():
        raise ValueError("Invalid diagnostic labels for dataset")
    for col in ["target_count", "denominator_count"]:
        if (data[col] < 0).any() or not np.allclose(data[col], np.round(data[col])):
            raise ValueError("Event counts must be nonnegative integers")
    if (data.target_count > data.denominator_count).any():
        raise ValueError("Target exceeds denominator")
    data["content_id"] = data.content_id.astype(str)
    if dataset == "dyslexia" and not data.content_id.isin(["T1", "T4", "T5"]).all():
        raise ValueError("Dyslexia contents must be T1/T4/T5")
    fraction = data.target_count.div(data.denominator_count.replace(0, np.nan))
    if "proportion" in data:
        supplied = pd.to_numeric(data.proportion, errors="raise")
        if not np.allclose(supplied, fraction, equal_nan=True, rtol=1e-7, atol=1e-10):
            raise ValueError("Input proportion conflicts with counts/zero-denominator rule")
    data["proportion"] = fraction
    rows = []
    keys = ["task", "subject_id", "stratify_label", "measure"] + (
        ["content_id"] if dataset == "dyslexia" else []
    )
    for key, part in data.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        valid = part[part.denominator_count > 0]
        row["n_available_contents"] = len(valid)
        for metric in ["proportion", "target_count", "denominator_count"]:
            row[metric] = valid[metric].mean() if len(valid) else np.nan
        if "line_availability" in part:
            # Use directional availability independently of the behavior denominator.
            directional = (
                part[part.direction_total_count.fillna(0) > 0]
                if "direction_total_count" in part
                else part
            )
            values = pd.to_numeric(directional.line_availability, errors="raise").dropna()
            if not np.isfinite(values).all() or not values.between(0, 1).all():
                raise ValueError("Invalid line-label availability")
            row["line_availability"] = values.mean() if len(values) else np.nan
        rows.append(row)
    people = pd.DataFrame(rows)
    people["group"] = people.stratify_label.map(labels)
    if dataset == "dyslexia":
        people = people.drop(columns="task").rename(columns={"content_id": "task"})
    else:
        people["task"] = "adhd"
    grouped = people
    if dataset == "adhd":
        extra = people[people.stratify_label.isin([2, 3])].copy()
        extra["group"] = "Merged ADHD"
        grouped = pd.concat([people, extra], ignore_index=True)
    metrics = ["proportion", "target_count", "denominator_count", "n_available_contents"] + (
        ["line_availability"] if "line_availability" in people else []
    )
    result = []
    for key, part in grouped.groupby(["task", "group", "measure"], sort=False):
        row = dict(zip(["task", "group", "measure"], key))
        row["n_participants"] = part.subject_id.nunique()
        for metric in metrics:
            values = part[metric].dropna()
            row.update(
                {
                    metric + "_mean": values.mean(),
                    metric + "_sd": values.std(ddof=1),
                    metric + "_n": len(values),
                }
            )
        result.append(row)
    return people, pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["adhd", "dyslexia"])
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, sources = load(args.input, "participant_content.csv", args.dataset)
    people, groups = summarize(data, args.dataset)
    with staged_outputs(args.output) as (stage,):
        people.to_csv(stage / "participant_summary.csv", index=False)
        groups.to_csv(stage / "group_summary.csv", index=False)
        table = groups[
            [
                "task",
                "group",
                "measure",
                "n_participants",
                "proportion_n",
                "proportion_mean",
                "proportion_sd",
            ]
        ].copy()
        table["proportion_percent_mean"] = table.proportion_mean * 100
        table["proportion_percent_sd"] = table.proportion_sd * 100
        table.to_csv(stage / "behavior_table.csv", index=False)
        provenance(
            stage,
            sources,
            dataset=args.dataset,
            aggregation="Ratios within participant/content; ADHD equal-content means over positive denominators, Dyslexia tasks separate; diagnostic-group mean/sample SD.",
            missing="Zero counts retained; zero denominators missing. SD is undefined for n<2. Proportion n counts nonmissing participants.",
            interpretation="All diagnostic participants regardless of prediction. Merged ADHD overlaps subtype groups. Descriptive only; no association with removal effects tested.",
        )
    print(f"Saved behavior CSV summaries to {args.output}")


if __name__ == "__main__":
    main()
