"""Independent ADHD-C/Control and ADHD-I/Control models on original folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .cv import FoldSplit, load_splits
from .data import TensorCache, validate_manifest, collate_subjects
from preprocessing.map_schema import frame_channels
from .models import ModelConfig, UnifiedSubjectModel, make_optimizer
from .scalar_scaling import configure_scalar_scaling
from .training import _is_better_loss, prepare_fold_data

TASK = "adhd_pairwise_binary"
TASKS = {
    "control-vs-c": ((1, 2), ("Control", "ADHD-C")),
    "control-vs-i": ((1, 3), ("Control", "ADHD-I")),
}


class BinaryBalancedBatchSampler(Sampler):
    """Draw equal numbers from two classes in training batches."""

    def __init__(self, targets, batch_size, seed=42, epoch_subjects=0, draw_tokens=False):
        """Validate binary targets and determine draws per epoch."""
        self.targets = np.asarray(targets, dtype=int)
        if set(self.targets) != {0, 1} or batch_size < 2 or batch_size % 2:
            raise ValueError("Balanced binary batches require both classes and an even batch size")
        self.q = batch_size // 2
        self.pools = [np.flatnonzero(self.targets == c) for c in (0, 1)]
        if min(map(len, self.pools)) < self.q:
            raise ValueError("Not enough unique train subjects per class for this batch size")
        if epoch_subjects < 0 or (epoch_subjects and epoch_subjects % batch_size):
            raise ValueError("epoch-subjects must be 0 or a positive multiple of batch size")
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        self.draw_tokens = draw_tokens
        self.n = epoch_subjects or math.ceil(max(map(len, self.pools)) / self.q) * batch_size

    def __len__(self):
        """Return the number of balanced batches in one epoch."""
        return self.n // self.batch_size

    def __iter__(self):
        """Yield reproducible equal-class subject draws."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        queues = [[], []]

        def take(c):
            """Draw from one shuffled class queue, avoiding duplicates in a batch."""
            selected = []
            while len(selected) < self.q:
                if not queues[c]:
                    queues[c] = rng.permutation(self.pools[c]).tolist()
                value = queues[c].pop(0)
                if value in selected:
                    queues[c].append(value)
                else:
                    selected.append(value)
            return selected

        for batch_number in range(len(self)):
            indices = take(0) + take(1)
            rng.shuffle(indices)
            yield (
                [(int(i), batch_number * self.batch_size + j) for j, i in enumerate(indices)]
                if self.draw_tokens
                else [int(i) for i in indices]
            )


class OriginalDrawBatchSampler(Sampler):
    """Draw each training participant once per epoch."""

    def __init__(self, size, batch_size, seed):
        """Store dataset size, batch size and random seed."""
        self.size, self.batch_size, self.seed, self.epoch = size, batch_size, seed, 0

    def __len__(self):
        """Return the number of original-draw batches."""
        return math.ceil(self.size / self.batch_size)

    def __iter__(self):
        """Yield shuffled subject indices with augmentation draw tokens."""
        indices = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch])
        ).permutation(self.size)
        for start in range(0, self.size, self.batch_size):
            yield [
                (int(i), start + j) for j, i in enumerate(indices[start : start + self.batch_size])
            ]


def task_definition(name):
    """Map one Control-versus-subtype task to binary labels."""
    if name not in TASKS:
        raise ValueError(f"Unknown pairwise task: {name}")
    groups, names = TASKS[name]
    return dict(zip(groups, (0, 1))), names


def write_json(path, value):
    """Write JSON through a temporary file before replacing the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n"
    )
    os.replace(temp, path)


def digest(value):
    """Hash a deterministic JSON representation of an experiment identity."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def serial_splits(splits):
    """Convert fold participant roles to JSON-compatible lists."""
    return [
        dict(
            fold=s.fold,
            **{
                role: getattr(s, role).tolist()
                for role in ("train_ids", "validation_ids", "test_ids")
            },
        )
        for s in splits
    ]


def class_counts(frame, ids):
    """Count both classes in one selected split role."""
    rows = frame.loc[frame.subject_id.isin(ids), ["subject_id", "label"]].drop_duplicates()
    if rows.subject_id.duplicated().any() or set(rows.subject_id) != set(ids):
        raise ValueError("Missing subject or inconsistent subgroup target")
    counts = rows.label.value_counts().reindex([0, 1], fill_value=0).to_numpy(int)
    if (counts <= 0).any():
        raise ValueError("Every filtered split role must contain both ADHD groups")
    return counts


def prepare_task(frame, original_splits, task_name):
    """Filter saved ADHD roles to Control and one subtype without reshuffling."""
    group_to_target, class_names = task_definition(task_name)
    if set(frame.dataset) != {"adhd"} or not frame.stratify_label.isin([1, 2, 3]).all():
        raise ValueError("Expected ADHD original groups 1,2,3")
    if not np.array_equal(frame.label.to_numpy(), frame.stratify_label.ne(1).astype(int)):
        raise ValueError("Source binary labels do not match original groups")
    subjects = frame[["subject_id", "stratify_label"]].drop_duplicates()
    if subjects.subject_id.duplicated().any() or set(subjects.stratify_label) != {1, 2, 3}:
        raise ValueError("Inconsistent or missing source groups")
    result = frame.loc[frame.stratify_label.isin(group_to_target)].copy()
    result["source_binary_label"] = result.label
    result["original_group"] = result.stratify_label.astype(int)
    result["label"] = result.original_group.map(group_to_target).astype(int)
    ids = set(result.subject_id)
    splits = [
        FoldSplit(
            s.fold,
            *[
                np.asarray([int(x) for x in getattr(s, role) if x in ids], dtype=np.int64)
                for role in ("train_ids", "validation_ids", "test_ids")
            ],
        )
        for s in original_splits
    ]
    seen = []
    for split in splits:
        roles = [set(getattr(split, r)) for r in ("train_ids", "validation_ids", "test_ids")]
        if set.union(*roles) != ids or any(
            roles[i] & roles[j] for i, j in ((0, 1), (0, 2), (1, 2))
        ):
            raise ValueError("Filtered split is incomplete or overlaps")
        for role in ("train_ids", "validation_ids", "test_ids"):
            class_counts(result, getattr(split, role))
        seen.extend(split.test_ids.tolist())
    if (
        len(splits) != 5
        or sorted(s.fold for s in splits) != list(range(5))
        or len(seen) != len(ids)
        or set(seen) != ids
    ):
        raise ValueError("Five test folds must cover each selected subject exactly once")
    source = frame.attrs["dataset_fingerprint"]
    result.attrs.update(
        pair_task=task_name, class_names=class_names, group_to_target=group_to_target
    )
    result.attrs["source_dataset_fingerprint"] = source
    result.attrs["dataset_fingerprint"] = digest(
        dict(
            task=TASK,
            pair_task=task_name,
            source=source,
            group_to_target=group_to_target,
            subjects=sorted(ids),
        )
    )
    return result, splits


def binary_metrics(labels, probabilities, threshold, class_names):
    """Calculate binary classification metrics from probabilities."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or set(y) != {0, 1}:
        raise ValueError("Expected aligned binary predictions containing both groups")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities")
    predicted = (p >= threshold).astype(int)
    cm = confusion_matrix(y, predicted, labels=[0, 1])
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predicted, labels=[0, 1], zero_division=0
    )
    result = dict(
        auroc=float(roc_auc_score(y, p)),
        accuracy=float(accuracy_score(y, predicted)),
        balanced_accuracy=float(recall.mean()),
        macro_f1=float(f1.mean()),
        f1=float(f1[1]),
        sensitivity=float(recall[1]),
        specificity=float(recall[0]),
        log_loss=float(log_loss(y, np.column_stack([1 - p, p]), labels=[0, 1])),
    )
    for c, name in enumerate(class_names):
        result.update(
            {
                f"precision_{name}": float(precision[c]),
                f"recall_{name}": float(recall[c]),
                f"f1_{name}": float(f1[c]),
                f"support_{name}": int(support[c]),
            }
        )
    return result, cm


def write_evaluation(directory, predictions, threshold, class_names):
    """Save classification metrics and prediction-group counts."""
    directory.mkdir(parents=True, exist_ok=True)
    scores, cm = binary_metrics(predictions.label, predictions.probability, threshold, class_names)
    pd.DataFrame(cm, index=pd.Index(class_names, name="true_class"), columns=class_names).to_csv(
        directory / "confusion_matrix.csv"
    )
    pd.DataFrame(
        [
            dict(
                class_id=c,
                class_name=name,
                **{k: scores[f"{k}_{name}"] for k in ("precision", "recall", "f1", "support")},
            )
            for c, name in enumerate(class_names)
        ]
    ).to_csv(directory / "per_class_metrics.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    plot = ax.imshow(cm, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            str(value),
            ha="center",
            va="center",
            color="white" if value > cm.max() / 2 else "black",
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted class",
        ylabel="True class",
        title=f"{class_names[0]} vs {class_names[1]}",
    )
    fig.colorbar(plot, ax=ax, label="Subjects")
    fig.tight_layout()
    fig.savefig(directory / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    return scores


def epoch(model, loader, criterion, device, threshold, optimizer=None):
    """Train or evaluate one epoch and collect predictions and attention."""
    class_names = loader.dataset.frame.attrs["class_names"]
    target_to_group = {v: k for k, v in loader.dataset.frame.attrs["group_to_target"].items()}
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    count = 0
    records = []
    attention = []
    for raw in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in raw.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            if "packed_images" in batch:
                logits, weights = model.forward_packed(
                    batch["packed_images"],
                    batch["packed_scalars"],
                    batch["observation_group_index"],
                    batch["group_subject_index"],
                    batch["group_position"],
                    batch["num_subjects"],
                    batch["max_groups"],
                )
            else:
                logits, weights = model(
                    batch["images"], batch["scalars"], batch["segment_mask"], batch["group_mask"]
                )
            if logits.shape != batch["labels"].shape:
                raise ValueError("Binary model must produce one logit per subject")
            loss = criterion(logits, batch["labels"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite binary cross entropy")
            if training:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * len(logits)
        count += len(logits)
        probabilities = torch.sigmoid(logits).detach().cpu().tolist()
        labels = batch["labels"].detach().cpu().long().tolist()
        ids = batch["subject_ids"].detach().cpu().tolist()
        w = weights.detach().cpu().numpy()
        for i, (sid, y, prob) in enumerate(zip(ids, labels, probabilities)):
            pred = int(prob >= threshold)
            records.append(
                dict(
                    subject_id=int(sid),
                    label=y,
                    original_group=target_to_group[y],
                    true_class=class_names[y],
                    probability=prob,
                    predicted=pred,
                    predicted_class=class_names[pred],
                    threshold=threshold,
                )
            )
            records[-1][f"probability_{class_names[0]}"] = 1 - prob
            records[-1][f"probability_{class_names[1]}"] = prob
            for j, content in enumerate(raw["content_ids"][i]):
                attention.append(
                    dict(subject_id=int(sid), content_id=content, weight=float(w[i, j]))
                )
    predictions = pd.DataFrame(records)
    scores, _ = binary_metrics(predictions.label, predictions.probability, threshold, class_names)
    scores["loss"] = total_loss / count
    return scores, predictions, pd.DataFrame(attention)


def better(current, best):
    """Prefer lower validation loss, using AUROC only to break ties."""
    if best is None:
        return True
    return _is_better_loss(current["auroc"], current["loss"], best["loss"], best["auroc"])


def rng_state(loader):
    """Capture random generator states for training resumption."""
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        loader=loader.generator.get_state(),
    )


def restore_rng(state, loader):
    """Restore saved random generator states before resumed training."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    loader.generator.set_state(state["loader"].cpu())


def run_fold(frame, split, model_config, settings, device, output, resume=True, events=None):
    """Train one Control-versus-ADHD-subtype fold.

    Fit normalization on training participants. Select by validation loss,
    using AUROC to break ties; evaluate without coordinate jitter.
    """
    class_names = frame.attrs["class_names"]
    group_to_target = frame.attrs["group_to_target"]
    task_name = frame.attrs["pair_task"]
    folder = output / f"fold_{split.fold}"
    folder.mkdir(parents=True, exist_ok=True)
    if not resume and any(folder.iterdir()):
        raise ValueError("--no-resume requires an empty fold directory")
    seed = settings["seed"] + split.fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cache = TensorCache()
    # Fit normalization on training participants and reuse it for the other splits.
    image, scalar, loaders = prepare_fold_data(
        frame,
        split,
        cache,
        settings["percentile"],
        settings["batch_size"],
        settings["num_workers"],
        seed,
        model_config.map_channels,
    )
    normalization = dict(
        image_clip=image.clip.tolist(),
        image_mean=image.mean.tolist(),
        image_std=image.std.tolist(),
        scalar_mean=scalar.mean.tolist(),
        scalar_std=scalar.std.tolist(),
        scalar_scaling=scalar.method,
    )
    roles = {r: getattr(split, f"{r}_ids") for r in ("train", "validation", "test")}
    counts = {r: class_counts(frame, ids) for r, ids in roles.items()}
    # The subtype profile balances training draws rather than weighting the loss.
    pos_weight = (
        float(counts["train"][0] / counts["train"][1])
        if settings["class_weight"] == "balanced"
        else 1.0
    )
    augmented = settings.get("augmentation", "none") == "coordinate-jitter"
    if augmented:
        # Apply jitter only to training draws.
        if events is None or settings["num_workers"] != 0:
            raise ValueError("Coordinate jitter requires verified events and --num-workers 0")
        from .adhd_subtype_augmentation import AugmentedSubjectDataset

        train_frame = frame.copy()
        train_frame["target"] = train_frame.label
        dataset = AugmentedSubjectDataset(
            train_frame,
            split.train_ids,
            cache,
            image,
            scalar,
            events=events,
            probability=settings["augmentation_prob"],
            sigma=settings["jitter_sigma_px"],
            maximum=settings["jitter_max_px"],
            seed=seed,
            map_channels=model_config.map_channels,
        )
        loaders["train"] = DataLoader(
            dataset,
            batch_sampler=OriginalDrawBatchSampler(len(dataset), settings["batch_size"], seed),
            num_workers=0,
            collate_fn=collate_subjects,
            generator=torch.Generator().manual_seed(seed),
        )
    sampling = settings.get("sampling", "original")
    if sampling == "balanced-batch":
        # Each training batch has equal class counts; repeats may occur across batches.
        dataset = loaders["train"].dataset
        targets = [
            int(frame.loc[frame.subject_id.eq(sid), "label"].iloc[0]) for sid in dataset.subject_ids
        ]
        sampler = BinaryBalancedBatchSampler(
            targets,
            settings["batch_size"],
            seed,
            settings.get("epoch_subjects", 0),
            draw_tokens=augmented,
        )
        loaders["train"] = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=settings["num_workers"],
            collate_fn=collate_subjects,
            generator=torch.Generator().manual_seed(seed),
        )
        sampling_policy = dict(
            mode=sampling,
            train_ids=dataset.subject_ids,
            train_class_counts=counts["train"].tolist(),
            batch_size=sampler.batch_size,
            per_class_per_batch=sampler.q,
            epoch_draws=sampler.n,
            updates_per_epoch=len(sampler),
            per_class_epoch_draws=sampler.n // 2,
            policy="class permutation queues; no duplicates within batch; repeats across batches; train only",
        )
    elif sampling != "original" or settings.get("epoch_subjects", 0):
        raise ValueError("epoch-subjects is supported only with balanced-batch")
    model = UnifiedSubjectModel(model_config).to(device)
    optimizer = make_optimizer(
        model, settings["backbone_lr"], settings["heads_lr"], settings["weight_decay"]
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    identity = dict(
        task=TASK,
        pair_task=task_name,
        class_names=class_names,
        group_to_target=group_to_target,
        dataset_fingerprint=frame.attrs["dataset_fingerprint"],
        model=model_config.serializable(),
        settings={k: v for k, v in settings.items() if k not in ("epochs", "patience")},
        split=serial_splits([split])[0],
    )
    if augmented:
        identity["augmentation_provenance"] = frame.attrs.get("augmentation_provenance")
    # Allow epochs and patience to change when resuming the same experiment.
    fingerprint = digest(identity)
    last = folder / "last_checkpoint.pt"
    history = []
    best = None
    start = 0
    stale = 0
    if resume and last.exists():
        # Resume the optimizer and random generators from the saved epoch.
        state = torch.load(last, map_location=device, weights_only=False)
        if state.get("task") != TASK or state.get("fingerprint") != fingerprint:
            raise ValueError("Incompatible pairwise checkpoint")
        if state["normalization"] != normalization:
            raise ValueError("Train normalization differs from saved checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        start, stale = int(state["epoch"]) + 1, int(state["stale"])
        saved = torch.load(folder / "best_checkpoint.pt", map_location="cpu", weights_only=False)
        if (
            best is None
            or saved.get("fingerprint") != fingerprint
            or saved["epoch"] != best["epoch"]
        ):
            raise ValueError("Best checkpoint differs from resume state")
        restore_rng(state["rng"], loaders["train"])
    elif resume and any(folder.iterdir()):
        raise ValueError("Existing fold has no resumable checkpoint; choose a new experiment name")
    if sampling == "balanced-batch":
        write_json(folder / "sampling_policy.json", sampling_policy)
    write_json(folder / "normalization.json", normalization)
    write_json(
        folder / "fit_audit.json",
        dict(
            task=TASK,
            pair_task=task_name,
            class_names=class_names,
            train_ids=split.train_ids.tolist(),
            validation_ids=split.validation_ids.tolist(),
            test_ids=split.test_ids.tolist(),
            class_counts={k: v.tolist() for k, v in counts.items()},
            pos_weight=pos_weight,
            class_weight=settings["class_weight"],
            refit_train_validation=False,
            normalization_fit_ids=split.train_ids.tolist(),
            weighting_unit="subjects",
        ),
    )
    for e in range(start, settings["epochs"]):
        if stale >= settings["patience"]:
            break
        if sampling == "balanced-batch" or augmented:
            loaders["train"].batch_sampler.epoch = e
        if augmented:
            loaders["train"].dataset.epoch = e
            loaders["train"].dataset.audit = []
        train, train_predictions, _ = epoch(
            model, loaders["train"], criterion, device, settings["threshold"], optimizer
        )
        if sampling == "balanced-batch":
            # Record actual draws to check the realized class balance.
            train_predictions.insert(0, "draw_index", range(len(train_predictions)))
            train_predictions["batch_index"] = (
                train_predictions.draw_index // settings["batch_size"]
            )
            train_predictions["epoch"] = e
            audit_dir = folder / "sampling_audit"
            audit_dir.mkdir(exist_ok=True)
            train_predictions[
                ["epoch", "draw_index", "batch_index", "subject_id", "label", "original_group"]
            ].to_csv(audit_dir / f"epoch_{e:04d}.csv", index=False)

        if augmented:
            # Track requested jitter separately from actual coordinate changes.
            audit = pd.DataFrame(loaders["train"].dataset.audit)
            if len(audit) != len(train_predictions) or not set(audit.subject_id).issubset(
                set(split.train_ids)
            ):
                raise ValueError("Invalid train augmentation audit")
            audit["batch_index"] = audit.draw // settings["batch_size"]
            audit_dir = folder / "augmentation_audit"
            audit_dir.mkdir(exist_ok=True)
            audit.to_csv(audit_dir / f"epoch_{e:04d}.csv", index=False)
        val, _, _ = epoch(model, loaders["validation"], criterion, device, settings["threshold"])
        history.append(
            dict(
                epoch=e,
                **{f"train_{k}": v for k, v in train.items()},
                **{f"validation_{k}": v for k, v in val.items()},
            )
        )
        improved = better(val, best)
        if improved:
            # Compare validation loss first, then AUROC within the tie tolerance.
            best = dict(epoch=e, loss=val["loss"], auroc=val["auroc"])
            torch.save(
                dict(
                    task=TASK,
                    pair_task=task_name,
                    fingerprint=fingerprint,
                    identity=identity,
                    model=model.state_dict(),
                    model_config=model_config.serializable(),
                    epoch=e,
                    monitor="loss",
                    validation_metrics=val,
                    normalization=normalization,
                    class_names=class_names,
                    group_to_target=group_to_target,
                ),
                folder / "best_checkpoint.pt",
            )
        stale = 0 if improved else stale + 1
        # Save generator states after the epoch for resumption.
        torch.save(
            dict(
                task=TASK,
                pair_task=task_name,
                fingerprint=fingerprint,
                identity=identity,
                normalization=normalization,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=e,
                history=history,
                best=best,
                stale=stale,
                rng=rng_state(loaders["train"]),
            ),
            last,
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(
            f"Fold {split.fold}, epoch {e+1}: train loss={train['loss']:.5f}, "
            f"validation loss={val['loss']:.5f}, AUROC={val['auroc']:.4f}, "
            f"macro-F1={val['macro_f1']:.4f}, stale={stale}",
            flush=True,
        )
    if not history:
        raise ValueError("No training checkpoint available")
    # Evaluate the test split only after checkpoint selection.
    payload = torch.load(folder / "best_checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    test_scores = None
    for role in ("validation", "test"):
        scores, predictions, attention = epoch(
            model, loaders[role], criterion, device, settings["threshold"]
        )
        predictions["fold"] = split.fold
        predictions.to_csv(folder / f"{role}_predictions.csv", index=False)
        eval_dest = folder if role == "test" else folder / "validation"
        write_evaluation(eval_dest, predictions, settings["threshold"], class_names)
        write_json(eval_dest / "evaluation_metrics.json", scores)
        attention.to_csv(folder / f"{role}_attention_weights.csv", index=False)
        if role == "test":
            test_scores = scores
    write_json(
        folder / "metrics.json",
        dict(
            fold=split.fold,
            best_epoch=payload["epoch"],
            checkpoint_monitor="loss",
            **{f"test_{k}": v for k, v in test_scores.items()},
        ),
    )
    write_json(
        folder / "checkpoint_selection.json",
        dict(
            task=TASK,
            pair_task=task_name,
            fingerprint=fingerprint,
            primary_monitor="loss",
            best=best,
        ),
    )


def aggregate(output, frame, threshold):
    """Combine available fold predictions and summarize performance."""
    class_names = frame.attrs["class_names"]
    complete = [
        f
        for f in range(5)
        if (output / f"fold_{f}" / "checkpoint_selection.json").exists()
        and all(
            (output / f"fold_{f}" / n).exists() for n in ("metrics.json", "test_predictions.csv")
        )
    ]
    if not complete:
        return []
    truth = frame[["subject_id", "label"]].drop_duplicates().set_index("subject_id").label
    predictions = pd.concat(
        [pd.read_csv(output / f"fold_{f}" / "test_predictions.csv") for f in complete]
    ).sort_values("subject_id")
    if predictions.subject_id.duplicated().any() or not np.array_equal(
        predictions.label, truth.loc[predictions.subject_id]
    ):
        raise ValueError("Invalid OOF subjects/labels")
    full = len(complete) == 5
    if full and set(predictions.subject_id) != set(truth.index):
        raise ValueError("OOF subjects do not cover all selected participants")
    table = pd.DataFrame(
        [json.loads((output / f"fold_{f}" / "metrics.json").read_text()) for f in complete]
    ).sort_values("fold")
    predictions.to_csv(output / "oof_predictions.csv", index=False)
    table.to_csv(output / "fold_metrics.csv", index=False)
    pooled = write_evaluation(output, predictions, threshold, class_names)
    numeric = table.select_dtypes("number").drop(columns=["fold", "best_epoch"], errors="ignore")
    write_json(
        output / "summary.json",
        dict(
            task=TASK,
            pair_task=frame.attrs["pair_task"],
            class_names=class_names,
            positive_class=class_names[1],
            checkpoint_monitor="loss",
            early_stopping_monitor="loss",
            completed_folds=complete,
            complete_oof=full,
            n_subjects=len(predictions),
            fold_mean=numeric.mean().to_dict(),
            fold_std=numeric.std().to_dict() if len(table) > 1 else {k: None for k in numeric},
            pooled_oof=pooled if full else None,
            pooled_partial=None if full else pooled,
            interpretation="Binary discrimination of the selected pair; the third group is excluded",
        ),
    )
    return complete


def parser():
    """Define arguments for Control-versus-ADHD-subtype training."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument(
        "--splits-file",
        type=Path,
        required=True,
        help="Original full-cohort splits; no new allocation",
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs_pairwise/adhd"))
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--experiment-name", default="loss_balanced_pairwise")
    p.add_argument("--input-mode", choices=["scalar", "image", "multimodal"], default="multimodal")
    p.add_argument(
        "--map-channels",
        choices=["all", "c1", "c2", "c3", "c1,c2", "c1,c3", "c2,c3"],
        default="all",
    )
    for flag, default in [
        ("cnn-width", 64),
        ("scalar-hidden-dim", 16),
        ("observation-dim", 64),
        ("attention-dim", 8),
        ("classifier-hidden-dim", 32),
        ("epochs", 150),
        ("patience", 25),
        ("batch-size", 4),
        ("num-workers", 0),
        ("threads", 2),
        ("seed", 42),
    ]:
        p.add_argument("--" + flag, type=int, default=default)
    for flag, default in [
        ("backbone-lr", 1e-5),
        ("heads-lr", 1e-4),
        ("weight-decay", 1e-3),
        ("dropout", 0.5),
        ("percentile", 99.0),
        ("threshold", 0.5),
    ]:
        p.add_argument("--" + flag, type=float, default=default)
    p.add_argument("--augmentation", choices=["none", "coordinate-jitter"], default="none")
    p.add_argument("--augmentation-prob", type=float, default=0.5)
    p.add_argument("--jitter-sigma-px", type=float, default=1.0)
    p.add_argument("--jitter-max-px", type=float, default=2.0)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--stimuli", type=Path, required=True)
    p.add_argument("--sampling", choices=["original", "balanced-batch"], default="original")
    p.add_argument(
        "--epoch-subjects",
        type=int,
        default=0,
        help="Balanced train draws per epoch; 0 covers majority class via permutation queues",
    )
    p.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    return p


def main(argv=None):
    """Validate inputs and run the selected subtype experiment."""
    p = parser()
    args = p.parse_args(argv)
    for k in (
        "cnn_width",
        "scalar_hidden_dim",
        "observation_dim",
        "attention_dim",
        "epochs",
        "patience",
        "batch_size",
        "threads",
        "backbone_lr",
        "heads_lr",
    ):
        if not np.isfinite(getattr(args, k)) or getattr(args, k) <= 0:
            p.error(f"{k} must be positive")
    if (
        args.classifier_hidden_dim < 0
        or args.num_workers < 0
        or not np.isfinite([args.dropout, args.weight_decay, args.threshold, args.percentile]).all()
        or not 0 <= args.dropout < 1
        or args.weight_decay < 0
        or not 0 < args.percentile <= 100
        or not 0 <= args.threshold <= 1
    ):
        p.error("Invalid dimensions, dropout, regularization, percentile or threshold")
    if (
        not np.isfinite([args.augmentation_prob, args.jitter_sigma_px, args.jitter_max_px]).all()
        or not 0 <= args.augmentation_prob <= 1
        or min(args.jitter_sigma_px, args.jitter_max_px) <= 0
    ):
        p.error("Invalid augmentation probability or jitter limits")
    if args.augmentation != "none" and args.num_workers != 0:
        p.error("Coordinate jitter requires --num-workers 0")
    if args.sampling == "balanced-batch" and args.batch_size % 2:
        p.error("balanced-batch requires an even --batch-size")
    if args.epoch_subjects < 0 or (
        args.epoch_subjects
        and (args.sampling != "balanced-batch" or args.epoch_subjects % args.batch_size)
    ):
        p.error("--epoch-subjects requires balanced-batch and must be a multiple of batch size")
    if args.input_mode == "scalar" and args.map_channels != "all":
        p.error("Scalar-only input does not use map selection")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    torch.set_num_threads(args.threads)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    source = validate_manifest(args.manifest.resolve(), "adhd")
    if set(source.representation_name) != {"adhd_all_valid_horizontal_c3"}:
        p.error("Expected adhd_all_valid_horizontal_c3 representation")
    # Validate shared splits against the full cohort before filtering the subtype.
    originals = load_splits(args.splits_file.resolve(), source)
    frame, splits = prepare_task(source, originals, args.task)
    group_to_target, class_names = task_definition(args.task)
    task_name = args.task
    frame = configure_scalar_scaling(frame)
    model = ModelConfig(
        input_mode=args.input_mode,
        cnn_width=args.cnn_width,
        scalar_hidden_dim=args.scalar_hidden_dim,
        observation_dim=args.observation_dim,
        attention_dim=args.attention_dim,
        classifier_hidden_dim=args.classifier_hidden_dim,
        dropout=args.dropout,
        image_channels=(
            frame_channels(frame)
            if args.map_channels == "all"
            else len(args.map_channels.split(","))
        ),
        map_channels=args.map_channels,
        num_classes=1,
    )
    keys = (
        "epochs",
        "patience",
        "batch_size",
        "backbone_lr",
        "heads_lr",
        "weight_decay",
        "percentile",
        "threshold",
        "num_workers",
        "seed",
        "class_weight",
    )
    settings = {k: getattr(args, k) for k in keys}
    # Keep original-sampling identities compatible with existing checkpoints.
    if args.sampling != "original":
        settings.update(sampling=args.sampling, epoch_subjects=args.epoch_subjects)
    events = None
    if args.augmentation != "none":
        from .adhd_subtype_augmentation import EventStore

        print("Verifying original events, maps, scalars and material regions...", flush=True)
        events = EventStore(frame, args.source, args.stimuli)
        frame.attrs["augmentation_provenance"] = dict(
            source_sha256=events.source_hash,
            materials=events.material_files,
            geometry_policy="text-line rectangles, not exact word AOIs; outside/unknown frozen",
            single_page_policy="frozen because page identity is ambiguous",
            implementation_version=1,
        )
        settings.update(
            augmentation=args.augmentation,
            augmentation_prob=args.augmentation_prob,
            jitter_sigma_px=args.jitter_sigma_px,
            jitter_max_px=args.jitter_max_px,
        )
    identity = dict(
        task=TASK,
        pair_task=task_name,
        class_names=class_names,
        group_to_target=group_to_target,
        dataset_fingerprint=frame.attrs["dataset_fingerprint"],
        model=model.serializable(),
        training={k: v for k, v in settings.items() if k not in ("epochs", "patience")},
        splits=serial_splits(splits),
        original_splits=serial_splits(originals),
    )
    if events is not None:
        identity["augmentation_provenance"] = frame.attrs["augmentation_provenance"]
    fingerprint = digest(identity)
    output = (args.output_dir / args.task / args.experiment_name).resolve()
    config_file = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if (
            not config_file.exists()
            or json.loads(config_file.read_text()).get("fingerprint") != fingerprint
        ):
            p.error("Incompatible output directory; use a new experiment name")
    selected = splits if args.fold is None else [splits[args.fold]]
    if args.no_resume and any(
        (output / f"fold_{s.fold}").exists() and any((output / f"fold_{s.fold}").iterdir())
        for s in selected
    ):
        p.error("--no-resume requires empty fold directories")
    output.mkdir(parents=True, exist_ok=True)
    meta = dict(
        task=TASK,
        pair_task=task_name,
        fingerprint=fingerprint,
        identity=identity,
        class_names=class_names,
        group_to_target=group_to_target,
        source_dataset_fingerprint=frame.attrs["source_dataset_fingerprint"],
        status="prepared" if args.prepare_only else "running",
    )
    write_json(config_file, meta)
    write_json(output / "arguments.json", vars(args))
    write_json(output / "original_splits.json", dict(folds=serial_splits(originals)))
    write_json(
        output / "splits.json",
        dict(folds=serial_splits(splits), policy="original roles; only selected pair retained"),
    )
    write_json(
        output / "class_mapping.json",
        dict(
            task=TASK,
            pair_task=task_name,
            class_names=class_names,
            group_to_target=group_to_target,
            positive_class=class_names[1],
            excluded_original_groups=sorted(set([1, 2, 3]) - set(group_to_target)),
            threshold=args.threshold,
            decision="sigmoid(logit) >= fixed threshold",
        ),
    )
    subjects = (
        frame[["subject_id", "original_group", "source_binary_label", "label"]]
        .drop_duplicates()
        .sort_values("subject_id")
    )
    subjects["class_name"] = subjects.label.map(dict(enumerate(class_names)))
    subjects.to_csv(output / "subjects.csv", index=False)
    source.loc[
        ~source.stratify_label.isin(group_to_target), ["subject_id", "stratify_label"]
    ].drop_duplicates().to_csv(output / "excluded_subjects.csv", index=False)
    counts = []
    for s in splits:
        for role in ("train", "validation", "test"):
            for c, n in enumerate(class_counts(frame, getattr(s, f"{role}_ids"))):
                counts.append(
                    dict(
                        fold=s.fold,
                        role=role,
                        class_id=c,
                        class_name=class_names[c],
                        n_subjects=int(n),
                    )
                )
    pd.DataFrame(counts).to_csv(output / "split_class_counts.csv", index=False)
    if events is not None:
        events.audit.to_csv(output / "raw_reconstruction_audit.csv", index=False)
        write_json(output / "augmentation_provenance.json", frame.attrs["augmentation_provenance"])
    if args.prepare_only:
        print(
            f"Prepared {output}: {len(subjects)} subjects ({args.task}), counts {subjects.label.value_counts().sort_index().to_dict()}",
            flush=True,
        )
        return
    try:
        for split in selected:
            print(f"Starting {args.task} fold {split.fold} on {device}", flush=True)
            run_fold(
                frame,
                split,
                model,
                settings,
                device,
                output,
                resume=not args.no_resume,
                events=events,
            )
        completed = aggregate(output, frame, args.threshold)
        meta.update(
            status="complete" if len(completed) == 5 else "partial", completed_folds=completed
        )
    except Exception as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(config_file, meta)
    print(f"Finished folds {meta['completed_folds']}. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
