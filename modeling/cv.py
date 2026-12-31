"""Subject-disjoint cyclic train/validation/test splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import json
from sklearn.model_selection import StratifiedKFold


@dataclass(frozen=True)
class FoldSplit:
    """Store one fold of disjoint train, validation and test participant IDs."""
    fold: int
    train_ids: np.ndarray
    validation_ids: np.ndarray
    test_ids: np.ndarray


def make_splits(frame: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> list[FoldSplit]:
    """Create stratified participant-level folds with cyclic validation roles."""
    subjects = frame[["subject_id", "stratify_label"]].drop_duplicates().sort_values("subject_id")
    if subjects.subject_id.duplicated().any():
        raise ValueError("A subject has multiple stratification labels")
    if int(subjects.stratify_label.value_counts().min()) < n_splits:
        raise ValueError("Too few subjects per stratum")
    ids = subjects.subject_id.to_numpy(np.int64)
    strata = subjects.stratify_label.to_numpy(np.int64)
    groups = [ids[test] for _, test in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(ids, strata)]
    all_ids = set(ids.tolist())
    result = []
    for fold in range(n_splits):
        test, validation = groups[fold], groups[(fold + 1) % n_splits]
        train = np.asarray(sorted(all_ids - set(test.tolist()) - set(validation.tolist())), dtype=np.int64)
        if set(train) & set(test) or set(train) & set(validation) or set(test) & set(validation):
            raise AssertionError("Subject leakage")
        result.append(FoldSplit(fold, train, validation, test))
    return result



def load_splits(path, frame):
    """Read saved folds and verify complete, disjoint participant roles."""
    raw = json.loads(path.read_text())["folds"]
    if len(raw) != 5 or sorted(x["fold"] for x in raw) != list(range(5)):
        raise ValueError("Expected five unique folds")
    all_ids = set(frame.subject_id.astype(int))
    result = []
    tests = []
    for x in sorted(raw, key=lambda x:x["fold"]):
        arrays = [np.asarray(x[k], dtype=np.int64) for k in ["train_ids", "validation_ids", "test_ids"]]
        sets = [set(a.tolist()) for a in arrays]
        if any(len(a) != len(s) or not len(a) for a,s in zip(arrays,sets)) or set.union(*sets) != all_ids or any(sets[i] & sets[j] for i,j in [(0,1),(0,2),(1,2)]):
            raise ValueError("Invalid, incomplete, or overlapping subject split")
        for ids in sets:
            if frame[frame.subject_id.isin(ids)].label.nunique() != 2:
                raise ValueError("Every role must contain both labels")
        result.append(FoldSplit(x["fold"], *arrays));tests.extend(arrays[2].tolist())
    if len(tests) != len(all_ids) or set(tests) != all_ids:
        raise ValueError("Test folds must cover every subject exactly once")
    return result
