"""Read the ADHD fixation-level table."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..representation_reading import Bounds


def _structure(frame: pd.DataFrame) -> dict[tuple[int, int, int], dict[str, int | bool]]:
    """Validate article/page structure and derive segment indices and continuity flags."""
    trials = frame[["id", "psid", "trial"]].drop_duplicates()
    subject_count = frame["id"].nunique()
    if subject_count == 0 or frame["psid"].nunique() != 22:
        raise ValueError("ADHD must contain at least one subject and 22 psids")
    per_subject_contents = trials.groupby("id")["psid"].nunique()
    if (per_subject_contents < 1).any() or (per_subject_contents > 22).any():
        raise ValueError("Every ADHD subject must contain between 1 and 22 psids")
    result: dict[tuple[int, int, int], dict[str, int | bool]] = {}
    counts = []
    for (subject_id, psid), content_trials in trials.groupby(["id", "psid"], sort=True):
        ordered = sorted(content_trials["trial"].astype(int).tolist())
        counts.append(len(ordered))
        if len(ordered) not in {1, 2}:
            raise ValueError(f"Expected one or two segments for {(subject_id, psid)}")
        adjacent = len(ordered) == 1 or ordered[1] == ordered[0] + 1
        if not adjacent:
            raise ValueError(f"Non-adjacent segments for {(subject_id, psid)}: {ordered}")
        ranges = []
        for trial in ordered:
            rows = frame[(frame["id"] == subject_id) & (frame["trial"] == trial)]
            line = pd.to_numeric(rows["line_page"], errors="coerce")
            word_id = pd.to_numeric(rows["witem"], errors="coerce")
            word_no = pd.to_numeric(rows["wno"], errors="coerce")
            valid = line.between(1, 4) & (word_id > 0) & word_no.notna()
            if not valid.any():
                raise ValueError(f"No valid words for {(subject_id, psid, trial)}")
            ranges.append((int(word_no[valid].min()), int(word_no[valid].max())))
        continuous = len(ranges) == 1 or ranges[1][0] > ranges[0][1]
        if not continuous:
            raise ValueError(f"Segment word order overlaps for {(subject_id, psid)}: {ranges}")
        for index, trial in enumerate(ordered):
            result[(int(subject_id), int(psid), trial)] = {"segment_index": index, "segment_count": len(ordered), "trials_adjacent": adjacent, "wno_continuous": continuous}
    if len(counts) != int(per_subject_contents.sum()) or not set(counts).issubset({1, 2}):
        raise ValueError("Every ADHD content must have one or two segments")
    return result


def iter_observations(source: Path, width: float = 1024.0, height: float = 768.0):
    # Expanded ADHD exports may be tab-separated despite the .csv suffix.
    """Yield ADHD page-level fixation and transition tables with participant, article and label metadata."""
    frame = pd.read_csv(source, encoding="utf-8-sig", sep=None, engine="python")
    frame.columns = [str(column).lstrip("\ufeff") for column in frame.columns]
    required = {"id", "group", "trial", "psid", "line_page", "witem", "wno", "fno", "fonset", "xpos", "ypos", "fixdur", "sacdur"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"ADHD source missing columns: {sorted(missing)}")
    if not pd.to_numeric(frame["group"], errors="coerce").isin([1, 2, 3]).all():
        raise ValueError("ADHD group must be 1 (Control), 2 (ADHD-C), or 3 (ADHD-I)")
    bounds = Bounds(0.0, 0.0, float(width), float(height))
    structure = _structure(frame)
    for (subject_id, trial), raw in frame.groupby(["id", "trial"], sort=True):
        raw = raw.sort_values(["fno", "fonset"], kind="stable").reset_index(drop=True)
        groups = pd.to_numeric(raw.group, errors="raise").astype(int).unique()
        psids = pd.to_numeric(raw.psid, errors="raise").astype(int).unique()
        if len(groups) != 1 or len(psids) != 1:
            raise ValueError(f"Mixed group/psid for subject {subject_id}, trial {trial}")
        group, psid = int(groups[0]), int(psids[0])
        segment = structure[(int(subject_id), psid, int(trial))]
        line = pd.to_numeric(raw.line_page, errors="coerce")
        word = pd.to_numeric(raw.witem, errors="coerce")
        aoi_valid = line.between(1, 4) & (word > 0)
        start = pd.to_numeric(raw.fonset, errors="coerce")
        duration = pd.to_numeric(raw.fixdur, errors="coerce")
        fix = pd.DataFrame({
            "x": raw.xpos, "y": raw.ypos, "duration_ms": duration,
            "start_ms": start, "end_ms": start + duration,
            "line": line, "valid_aoi": aoi_valid,
        })
        if len(raw) > 1:
            sac = pd.DataFrame({
                "start_x": raw.xpos.iloc[:-1].to_numpy(),
                "start_y": raw.ypos.iloc[:-1].to_numpy(),
                "end_x": raw.xpos.iloc[1:].to_numpy(),
                "end_y": raw.ypos.iloc[1:].to_numpy(),
                "duration_ms": pd.to_numeric(raw.sacdur.iloc[1:], errors="coerce").to_numpy(),
                "valid_aoi": aoi_valid.iloc[:-1].to_numpy() & aoi_valid.iloc[1:].to_numpy(),
            })
        else:
            sac = pd.DataFrame(columns=["start_x", "start_y", "end_x", "end_y", "duration_ms", "valid_aoi"])
        yield {
            "dataset": "adhd", "subject_id": int(subject_id),
            "observation_id": str(int(trial)), "content_id": str(psid),
            **segment, "label": int(group != 1),
            "stratify_label": group, "fixations": fix, "saccades": sac,
            "bounds": bounds,
        }
