"""Validate summary inputs and record their provenance."""

from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd


def load(specs, filename, task=None, *, require_assignment=False):
    frames, sources = [], []
    for spec in specs:
        if require_assignment and "=" not in spec:
            raise ValueError("Each input must use TASK=PATH")
        assigned, path = spec.split("=", 1) if "=" in spec else (task, spec)
        if require_assignment and (not assigned.strip() or not path.strip()):
            raise ValueError("Each input must use nonempty TASK=PATH")
        path = Path(path)
        files = sorted(path.rglob(filename)) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No {filename} under {path}")
        for file in files:
            data = pd.read_csv(file, dtype={"subject_id": str, "content_id": str})
            if assigned is not None:
                if "task" in data and not data.task.astype(str).eq(assigned).all():
                    raise ValueError("Conflicting task assignment")
                data["task"] = assigned
            if "task" not in data:
                raise ValueError("Use TASK=PATH to identify the analysis")
            frames.append(data)
            sources.append(
                {
                    "path": str(file.resolve()),
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
            )
    return pd.concat(frames, ignore_index=True), sources


def required(data, names):
    if data.empty:
        raise ValueError("No observations")
    if not set(names).issubset(data):
        raise ValueError(f"Missing columns: {sorted(set(names)-set(data))}")
    if data[list(names)].isna().any().any():
        raise ValueError("Required fields contain missing values")
    for name in names:
        if data[name].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {name}")


def finite(data, names):
    for name in names:
        data[name] = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Non-finite {name}")


def unique(data, keys):
    if data.duplicated(keys).any():
        raise ValueError(f"Duplicate rows for {keys}")


def participant_labels(data, column):
    if data.groupby(["task", "subject_id"])[column].nunique().gt(1).any():
        raise ValueError("Conflicting participant labels")
    if "fold" in data:
        if (
            data.fold.isna().any()
            or data.groupby(["task", "subject_id"]).fold.nunique().gt(1).any()
        ):
            raise ValueError("Conflicting participant folds")


def provenance(stage, sources, **settings):
    meta = {
        "sources": sources,
        **settings,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "outputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in stage.iterdir()
            if p.is_file()
        },
    }
    (stage / "provenance.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
