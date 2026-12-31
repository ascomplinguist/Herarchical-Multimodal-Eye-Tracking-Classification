"""Participant/group event-removal summaries from content_means.csv."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.output import staged_outputs
from . import TASKS
from .common import load, required, finite, unique, participant_labels, provenance

VALUES = ["target_delta", "control_delta", "excess"]


def summarize(frame, dataset):
    if dataset not in ["adhd", "dyslexia"]:
        raise ValueError("Unsupported dataset")
    required(frame, ["task", "subject_id", "group", "content_id", "channel", "condition", *VALUES])
    data = frame.copy()
    finite(data, VALUES)
    if not data.group.isin(["TN", "TP", "FP", "FN"]).all():
        raise ValueError("Invalid prediction subgroup")
    unique(data, ["task", "subject_id", "content_id", "channel", "condition"])
    participant_labels(data, "group")
    if not np.allclose(data.excess, data.target_delta - data.control_delta, rtol=1e-7, atol=1e-10):
        raise ValueError("Excess must equal paired target_delta minus control_delta")
    data["content_id"] = data.content_id.astype(str)
    if dataset == "dyslexia":
        if data.task.nunique() != 1 or not data.content_id.isin(["T1", "T4", "T5"]).all():
            raise ValueError("Dyslexia requires one model with T1/T4/T5 content identifiers")
        people = data.drop(columns="task").rename(columns={"content_id": "task"}).copy()
        people["contents"] = 1
    else:
        keys = ["task", "subject_id", "group", "channel", "condition"]
        people = data.groupby(keys, as_index=False).agg(
            **{c: (c, "mean") for c in VALUES}, contents=("content_id", "nunique")
        )
    rows = []
    for keys, part in people.groupby(["task", "group", "channel", "condition"], sort=False):
        row = dict(zip(["task", "group", "channel", "condition"], keys))
        row["n"] = part.subject_id.nunique()
        row["contents_min"] = int(part.contents.min())
        row["contents_median"] = float(part.contents.median())
        row["contents_max"] = int(part.contents.max())
        for metric in VALUES:
            values = part[metric]
            row.update(
                {
                    metric + "_median": values.median(),
                    metric + "_q1": values.quantile(0.25),
                    metric + "_q3": values.quantile(0.75),
                    metric + "_positive": int((values > 0).sum()),
                    metric + "_negative": int((values < 0).sum()),
                    metric + "_zero": int((values == 0).sum()),
                }
            )
        rows.append(row)
    return people, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["adhd", "dyslexia"])
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        help="ADHD: TASK=CSV/DIRECTORY; Dyslexia: CSV/DIRECTORY",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.dataset == "adhd":
        for spec in args.input:
            if "=" not in spec or spec.split("=", 1)[0] not in TASKS:
                parser.error(
                    "Each ADHD input must use TASK=PATH; TASK is merged, control-vs-c or control-vs-i"
                )
    data, sources = load(
        args.input,
        "content_means.csv",
        "dyslexia" if args.dataset == "dyslexia" else None,
        require_assignment=args.dataset == "adhd",
    )
    people, groups = summarize(data, args.dataset)
    with staged_outputs(args.output) as (stage,):
        people.to_csv(stage / "participant_summary.csv", index=False)
        groups.to_csv(stage / "group_summary.csv", index=False)
        provenance(
            stage,
            sources,
            dataset=args.dataset,
            aggregation="Input must already average successful matched repetitions within participant/content. ADHD: equal available-content mean. Dyslexia: separate reading tasks. Missing matched contents are excluded, never zero-filled.",
            interpretation="Positive target_delta means logit decrease; Excess is signed target minus control, not difference of subgroup medians. Original prediction groups retained. Descriptive only.",
        )
    print(f"Saved removal CSV summaries to {args.output}")


if __name__ == "__main__":
    main()
