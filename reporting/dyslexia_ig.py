"""Task-specific Dyslexia joint IG summaries; T1/T4/T5 are never averaged."""

from pathlib import Path
import hashlib
import pandas as pd
from . import COMPONENTS

READING_TASKS = ("T1", "T4", "T5")


def load_inputs(specs):
    frames, sources = [], []
    for spec in specs:
        if "=" in spec:
            assigned, spec = spec.split("=", 1)
            if assigned != "dyslexia":
                raise ValueError("Dyslexia inputs must use dyslexia=PATH")
        path = Path(spec)
        files = sorted(path.rglob("content_signed_ig.csv")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No content_signed_ig.csv under {path}")
        for file in files:
            data = pd.read_csv(file, dtype={"subject_id": str, "content_id": str})
            if "task" in data:
                if data.task.isin(READING_TASKS).all():
                    if "content_id" in data and not data.content_id.eq(data.task).all():
                        raise ValueError("Conflicting reading task/content identifiers")
                    data["content_id"] = data.task
                elif not data.task.eq("dyslexia").all():
                    raise ValueError("Unsupported Dyslexia task identifiers")
            if "content_id" not in data:
                raise ValueError("Dyslexia inputs require reading-task content_id")
            # Use the shared validator's task key, then summarize reading tasks separately.
            data["task"] = "merged"
            frames.append(data)
            sources.append(
                {
                    "path": str(file.resolve()),
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
            )
    return pd.concat(frames, ignore_index=True), sources


def summarize(frame):
    from .summarize_ig import summarize as common_summary

    frame = frame.copy()
    if "content_id" not in frame or not frame.content_id.isin(READING_TASKS).all():
        raise ValueError("Dyslexia content_id must be T1, T4 or T5")
    if "task" in frame and not frame.task.isin(["merged", "dyslexia", *READING_TASKS]).all():
        raise ValueError("Unsupported Dyslexia task identifiers")
    if "task" in frame:
        task_rows = frame.task.isin(READING_TASKS)
        if not frame.loc[task_rows, "task"].eq(frame.loc[task_rows, "content_id"]).all():
            raise ValueError("Conflicting reading task/content identifiers")
    frame["task"] = "merged"
    # Check subgroup/fold consistency across tasks before separating them.
    common_summary(frame)
    people, groups = [], []
    for task in READING_TASKS:
        local = frame[frame.content_id.eq(task)]
        if local.empty:
            continue
        participant, group, _ = common_summary(local)
        participant["task"] = task
        group["task"] = task
        people.append(participant)
        groups.append(group)
    people = pd.concat(people, ignore_index=True)
    groups = pd.concat(groups, ignore_index=True)
    table = groups.pivot(index="task", columns=["component", "group"], values="median_signed")
    columns = [(component, group) for component in COMPONENTS for group in ["TN", "TP"]]
    table = table.reindex(columns=pd.MultiIndex.from_tuples(columns))
    table.columns = [f"{c} {g}" for c, g in columns]
    table = (
        table.reindex([t for t in READING_TASKS if t in table.index])
        .reset_index()
        .rename(columns={"task": "Task"})
    )
    return people, groups, table
