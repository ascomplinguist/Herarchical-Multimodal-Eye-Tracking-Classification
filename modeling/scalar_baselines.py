"""Subject-level scalar features, train-only model selection and evaluation."""

from __future__ import annotations
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from preprocessing.asd_schema import scalar_features

DEFAULT_GRIDS = {
    "lr": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "svm": [
        {"kernel": ["linear"], "C": [0.01, 0.1, 1.0, 10.0, 100.0]},
        {"kernel": ["rbf"], "C": [0.01, 0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.01, 0.1]},
    ],
    "rf": {"max_depth": [3, 5, None], "min_samples_leaf": [4, 2, 1]},
}


def subject_features(frame, mode):
    """Average recordings within content, then average or concatenate contents."""
    features = list(scalar_features(frame))
    values = frame[features].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite source scalar features")
    subjects = (
        frame[["subject_id", "label", "stratify_label"]].drop_duplicates().sort_values("subject_id")
    )
    if subjects.subject_id.duplicated().any():
        raise ValueError("Inconsistent subject labels")
    f = frame.copy()
    f["content_id"] = f.content_id.astype(str)
    content = f.groupby(["subject_id", "content_id"], sort=True)[features].mean()
    if mode == "mean":
        x = content.groupby("subject_id")[features].mean().reindex(subjects.subject_id)
    elif mode == "content":
        ids = sorted(f.content_id.unique())
        columns = pd.MultiIndex.from_product([ids, features], names=["content_id", "feature"])
        x = (
            content.unstack("content_id")
            .swaplevel(0, 1, axis=1)
            .reindex(index=subjects.subject_id, columns=columns)
        )
        x.columns = [f"content={c}::{name}" for c, name in x.columns]
    else:
        raise ValueError("Unknown feature mode")
    if x.empty or np.isinf(x.to_numpy()).any():
        raise ValueError("Invalid feature matrix")
    x.index.name = "subject_id"
    return subjects.set_index("subject_id"), x


def build_pipeline(name, seed, class_weight, n_jobs):
    """Build an imputation/classifier pipeline, with scaling for LR and SVM."""
    weight = None if class_weight == "none" else "balanced"
    if name == "lr":
        estimator = LogisticRegression(
            solver="lbfgs", max_iter=5000, class_weight=weight, random_state=seed
        )
    elif name == "svm":
        estimator = SVC(probability=True, class_weight=weight, random_state=seed)
    elif name == "rf":
        estimator = RandomForestClassifier(
            n_estimators=300, class_weight=weight, random_state=seed, n_jobs=n_jobs
        )
    else:
        raise ValueError("Unknown model")
    steps = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True))
    ]
    if name in {"lr", "svm"}:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps + [("model", estimator)])


def candidates(name, grid, seed, class_weight, n_jobs):
    """Expand the fixed hyperparameter grid in deterministic order."""
    base = build_pipeline(name, seed, class_weight, n_jobs)
    allowed = {
        "lr": {"C"},
        "svm": {"C", "kernel", "gamma"},
        "rf": {
            "n_estimators",
            "max_depth",
            "min_samples_leaf",
            "min_samples_split",
            "max_features",
        },
    }[name]
    result = []
    for params in ParameterGrid(grid):
        if not set(params) <= allowed:
            raise ValueError(f"{name}: grid contains unsupported parameter names")
        result.append(params)
    if not result:
        raise ValueError("Empty parameter grid")
    return base, result


def probabilities(model, x, n_classes):
    """Return validated class probabilities in class-index order."""
    if not np.array_equal(model.classes_, np.arange(n_classes)):
        raise ValueError("Unexpected estimator class order")
    p = np.asarray(model.predict_proba(x), dtype=float)
    if (
        p.shape != (len(x), n_classes)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
        or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid class probabilities")
    return p / p.sum(1, keepdims=True)


def predicted_classes(p):
    """Apply the fixed 0.5 threshold to binary probabilities."""
    return (p[:, 1] >= 0.5).astype(int) if p.shape[1] == 2 else p.argmax(1)


def metrics(y, p):
    """Calculate held-out classification metrics from probabilities."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n = p.shape[1]
    if y.shape != (len(p),) or not np.isin(y, np.arange(n)).all():
        raise ValueError("Invalid labels/probabilities")
    predicted = predicted_classes(p)
    cm = confusion_matrix(y, predicted, labels=range(n))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=range(n), zero_division=0
    )
    auc = [
        float(roc_auc_score(y == c, p[:, c])) if 0 < (y == c).sum() < len(y) else None
        for c in range(n)
    ]
    result = dict(
        accuracy=float((y == predicted).mean()),
        macro_f1=float(f1.mean()),
        balanced_accuracy=float(recall.mean()) if (support > 0).all() else None,
        log_loss=float(log_loss(y, p, labels=list(range(n)))),
        macro_auroc_ovr=float(np.mean(auc)) if all(v is not None for v in auc) else None,
    )
    for c in range(n):
        result.update(
            {
                f"precision_{c}": float(precision[c]),
                f"recall_{c}": float(recall[c]),
                f"f1_{c}": float(f1[c]),
                f"support_{c}": int(support[c]),
                f"auroc_ovr_{c}": auc[c],
            }
        )
    if n == 2:
        result.update(
            auroc=auc[1],
            precision=float(precision[1]),
            sensitivity=float(recall[1]),
            specificity=float(recall[0]),
            f1=float(f1[1]),
        )
    return result, cm


def select_model(base, params_list, x_train, y_train, x_val, y_val, selection):
    """Fit on training data and select by the requested validation metric."""
    if set(x_train.index) & set(x_val.index):
        raise ValueError("Train/validation subjects overlap")
    n = len(np.unique(y_train))
    if set(y_train) != set(range(n)) or set(y_val) != set(range(n)):
        raise ValueError("All classes required in train/validation")
    key = "macro_auroc_ovr" if selection == "auroc" and n > 2 else selection
    best = None
    best_score = -np.inf
    records = []
    chosen = None
    for index, params in enumerate(params_list):
        model = clone(base).set_params(**{f"model__{k}": v for k, v in params.items()})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise ValueError(
                f"Candidate {params}: solver did not converge; increase iterations or revise grid"
            )
        p = probabilities(model, x_val, n)
        scores, _ = metrics(y_val, p)
        score = scores[key]
        if score is None or not np.isfinite(score):
            raise ValueError("Undefined validation selection score")
        records.append(
            dict(
                candidate_id=index,
                parameters=json.dumps(params, sort_keys=True),
                selection_score=score,
                **scores,
            )
        )
        # Keep the first candidate when validation scores tie.
        if score > best_score + 1e-12:
            best = model
            best_score = score
            chosen = index
    return best, chosen, pd.DataFrame(records)


def preprocessing(model, feature_names):
    """Record fitted imputation, indicators, and optional scaling values."""
    imputer = model.named_steps["imputer"]
    scaler = model.named_steps.get("scaler")
    out = dict(
        input_features=list(feature_names),
        imputer_strategy="train median; all-empty train columns filled with 0",
        imputer_statistics=imputer.statistics_.tolist(),
        missing_indicators=imputer.indicator_.features_.tolist(),
        transformed_features=imputer.get_feature_names_out(feature_names).tolist(),
    )
    if scaler is not None:
        out.update(
            scaler_mean=scaler.mean_.tolist(),
            scaler_scale=scaler.scale_.tolist(),
            scaler_n_samples_seen=int(scaler.n_samples_seen_),
        )
    return out


def prediction_frame(model, x, y, names, original_group, fold):
    """Format one fold's participant-level class probabilities."""
    p = probabilities(model, x, len(names))
    pred = predicted_classes(p)
    frame = pd.DataFrame(
        dict(
            subject_id=x.index.to_numpy(),
            fold=fold,
            label=np.asarray(y, dtype=int),
            original_group=np.asarray(original_group, dtype=int),
            predicted=pred,
            true_class=[names[c] for c in y],
            predicted_class=[names[c] for c in pred],
        )
    )
    for c, name in enumerate(names):
        frame[f"probability_{name}"] = p[:, c]
    return frame, p
