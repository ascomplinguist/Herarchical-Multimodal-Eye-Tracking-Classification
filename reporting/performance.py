"""Classification and input-ablation tables from analysis.report fold_metrics.csv."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.output import staged_outputs
from .common import load, required, finite, unique, provenance

METRICS = ("auroc", "balanced_accuracy", "sensitivity", "specificity", "f1")
DEFAULT_INPUTS = ("Multimodal", "Maps-only", "Scalars-only", "Map1", "Map2", "Map3")


def summarize(frame, reference="Multimodal", baselines=(), inputs=DEFAULT_INPUTS):
    required(frame, ["task", "model", "fold", *METRICS])
    frame = frame.copy()
    finite(frame, ["fold", *METRICS])
    unique(frame, ["task", "model", "fold"])
    if not frame[list(METRICS)].ge(0).all().all() or not frame[list(METRICS)].le(1).all().all():
        raise ValueError("Metrics must lie in [0,1]")
    for _, data in frame.groupby(["task", "model"]):
        if set(data.fold) != {0, 1, 2, 3, 4}:
            raise ValueError("Require exactly five test folds 0–4 per model")
    if reference in baselines:
        raise ValueError("Reference cannot also be a baseline")
    if len(set(baselines)) != len(baselines) or len(set(inputs)) != len(inputs):
        raise ValueError("Model lists must be unique")
    if set(baselines) & set(inputs):
        raise ValueError("Baseline and neural input-model lists must be disjoint")
    rows = []
    for (task, model), data in frame.groupby(["task", "model"], sort=False):
        row = {"task": task, "model": model}
        for metric in METRICS:
            row.update(
                {metric + "_mean": data[metric].mean(), metric + "_sd": data[metric].std(ddof=1)}
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    selected = []
    for task, data in summary.groupby("task", sort=False):
        lookup = data.set_index("model")
        if reference not in lookup.index:
            raise ValueError(f"Missing reference model for {task}")
        ref = lookup.loc[reference].to_dict()
        selected.append({"task": task, "role": "reference", "model": reference, **ref})
        if baselines:
            if not set(baselines).issubset(lookup.index):
                raise ValueError(f"Missing listed baseline for {task}")
            best = max(baselines, key=lambda name: lookup.loc[name, "auroc_mean"])
            selected.append(
                {
                    "task": task,
                    "role": "highest_observed_baseline",
                    "model": best,
                    **lookup.loc[best].to_dict(),
                }
            )
    ablation = summary[summary.model.isin(inputs)].copy()
    return summary, pd.DataFrame(selected), ablation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="TASK=analysis.report directory or CSV; directories discover fold_metrics.csv",
    )
    parser.add_argument("--reference", default="Multimodal")
    parser.add_argument("--baseline-models", nargs="*", default=[])
    parser.add_argument("--input-models", nargs="+", default=list(DEFAULT_INPUTS))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data, sources = load(args.input, "fold_metrics.csv", require_assignment=True)
    summary, table1, table2 = summarize(
        data, args.reference, args.baseline_models, args.input_models
    )
    with staged_outputs(args.output) as (stage,):
        summary.to_csv(stage / "model_summary.csv", index=False)
        table1.to_csv(stage / "classification_table.csv", index=False)
        table2.to_csv(stage / "ablation_table.csv", index=False)
        provenance(
            stage,
            sources,
            reference=args.reference,
            baseline_models=args.baseline_models,
            input_models=args.input_models,
            aggregation="Equal-weight five-fold means; sample SD (ddof=1), not confidence intervals.",
            baseline_selection="Highest observed mean test AUROC among explicitly listed baselines, ties by supplied order; descriptive, not validation selection or independent performance estimation.",
            inference="No new bootstrap, paired tests or significance claims. Use analysis.report for conditional intervals and paired differences.",
        )
    print(f"Saved performance CSV summaries to {args.output}")


if __name__ == "__main__":
    main()
