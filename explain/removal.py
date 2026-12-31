"""Count-matched event removal for fixed reading classifiers."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modeling.data import collate_subjects_packed, normalize_image
from .context import load_context
from .events import CONDITIONS, check_reconstruction, event_pools, extract_events, raw_observations
from .ig import SubjectIG


def _source_sha256(source: Path) -> str:
    """Hash raw input files and their relative filenames."""
    digest = hashlib.sha256()
    files = (
        [source]
        if source.is_file()
        else sorted(path for path in source.rglob("*") if path.is_file())
    )
    if not files:
        raise ValueError("Raw source has no files")
    for path in files:
        digest.update(str(path.relative_to(source) if source.is_dir() else path.name).encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _ordered_rows(frame: pd.DataFrame, subject_id: int) -> pd.DataFrame:
    """Align raw recordings with the model's packed input order."""
    rows = frame.loc[frame.subject_id == subject_id]
    ordered = pd.concat(
        [part.sort_values("segment_index") for _, part in rows.groupby("content_id", sort=True)]
    )
    return ordered.reset_index(drop=True).assign(packed_index=lambda x: np.arange(len(x)))


def _thresholds(context, raw: dict) -> pd.DataFrame:
    """Compute per-content event medians from the fold's training participants."""
    saved = torch.load(context.checkpoint_path, map_location="cpu", weights_only=False)
    split = saved["identity"].get("split", saved["identity"])
    train_ids = set(map(int, split["train_ids"]))
    rows = []
    for content_id, records in context.frame.loc[context.frame.subject_id.isin(train_ids)].groupby(
        "content_id"
    ):
        values = {0: [], 1: [], 2: []}
        for record in records.itertuples():
            key = (int(record.subject_id), str(record.observation_id))
            if key not in raw:
                raise ValueError(f"Missing training raw recording: {key}")
            events = extract_events(raw[key], -1, with_masks=False)
            values[0].extend(e.duration_ms for e in events[0])
            for channel in (1, 2):
                values[channel].extend(e.length for e in events[channel] if e.relation == "same")
        for channel, numbers in values.items():
            rows.append(
                {
                    "fold": context.fold,
                    "content_id": str(content_id),
                    "channel": channel,
                    "threshold": float(np.median(numbers)) if numbers else np.nan,
                    "n_train_events": len(numbers),
                }
            )
    return pd.DataFrame(rows)


def published_thresholds(context, compatibility: Path) -> pd.DataFrame:
    """Load and verify the checkpoint's saved training thresholds."""
    path = context.checkpoint_path.parent / "train_thresholds.csv"
    proof = json.loads(compatibility.read_text())
    if (
        not path.is_file()
        or proof.get("train_thresholds_sha256") != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError("Missing or mismatched published training thresholds")
    table = pd.read_csv(path, dtype={"content_id": str})
    required = {"fold", "content_id", "channel", "threshold", "n_train_events", "unit"}
    if not required.issubset(table) or table.duplicated(["content_id", "channel"]).any():
        raise ValueError("Invalid training threshold table")
    if not (table.fold == context.fold).all() or not table.channel.isin([0, 1, 2]).all():
        raise ValueError("Training thresholds belong to another fold or channel")
    for content in context.frame.content_id.astype(str).unique():
        local = table.loc[table.content_id == content]
        if set(local.channel) != {0, 1, 2}:
            raise ValueError(f"Missing training thresholds for content {content}")
        if (
            not np.isfinite(local.threshold).all()
            or (local.threshold < 0).any()
            or (local.n_train_events <= 0).any()
        ):
            raise ValueError(f"No valid original training threshold for content {content}")
    return table


def _removed_logit(
    engine: SubjectIG,
    original: dict[int, np.ndarray],
    events: list,
    chosen: np.ndarray,
    channel: int,
    image_stats,
) -> float:
    """Score one rebuilt map channel, keeping other inputs fixed."""
    selected = set(map(int, chosen))
    affected = sorted({events[i].packed_index for i in selected})
    if not affected:
        return float(engine.score(engine.features, engine.scalars))
    modified = {position: original[position].copy() for position in affected}
    for image in modified.values():
        image[channel].fill(0)
    for i, event in enumerate(events):
        if i not in selected and event.packed_index in modified:
            modified[event.packed_index][channel] += event.mask
    images = torch.as_tensor(
        np.stack([normalize_image(modified[position], image_stats) for position in affected]),
        device=engine.images.device,
    )
    with torch.no_grad():
        features = engine.features.clone()
        features[affected] = engine.encode(images)
        return float(engine.score(features, engine.scalars))


def run_removal(args) -> dict:
    """Remove count-matched events and record paired logit changes.

    Verify raw-map reconstruction before perturbation. Keep scalars and other
    map channels fixed, and summarize successful repetitions within content.
    """
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.events_per_trial, args.repetitions, args.chunk_size) < 1:
        raise ValueError("Event count, repetitions and chunk size must be positive")
    device = torch.device(args.device)
    context = load_context(
        args.checkpoint,
        args.manifest,
        args.predictions,
        device,
        compatibility=args.compatibility,
        experiment=args.experiment,
        mode=args.mode,
    )
    dataset_name = str(context.frame.dataset.iloc[0])
    if dataset_name not in {"adhd", "dyslexia"}:
        raise ValueError("Removal is restricted to reading models")
    # Fit thresholds on training participants; new data use the saved values.
    raw = raw_observations(dataset_name, args.source, require_complete=args.mode == "reproduce")
    if args.mode == "new-data":
        thresholds = published_thresholds(context, args.compatibility)
    else:
        thresholds = _thresholds(context, raw)
        if args.compatibility is not None:
            stored = published_thresholds(context, args.compatibility)
            current = thresholds.assign(content_id=thresholds.content_id.astype(str))
            joined = current.merge(
                stored,
                on=["fold", "content_id", "channel"],
                suffixes=("", "_saved"),
                validate="one_to_one",
            )
            if (
                len(joined) != len(current)
                or len(joined) != len(stored)
                or not np.allclose(
                    joined.threshold, joined.threshold_saved, rtol=0, atol=1e-10, equal_nan=True
                )
                or not (joined.n_train_events == joined.n_train_events_saved).all()
            ):
                raise ValueError(
                    "Recomputed training thresholds differ from the published fold medians"
                )
    lookup = {
        (str(row.content_id), int(row.channel)): row.threshold for row in thresholds.itertuples()
    }
    available = set(context.dataset.subject_ids)
    if args.subjects is not None and (
        len(args.subjects) != len(set(args.subjects)) or not set(args.subjects).issubset(available)
    ):
        raise ValueError("Subjects must be unique participants available in the selected mode")
    selected = sorted(args.subjects) if args.subjects else sorted(available)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trial_rows, coverage_rows, audit_rows = [], [], []
    # Publish outputs only after all selected participants finish.
    with tempfile.TemporaryDirectory(
        prefix=f".{args.output.name}_", dir=args.output.parent
    ) as temporary:
        staging = Path(temporary)
        thresholds.to_csv(staging / "train_thresholds.csv", index=False)
        for subject_id in selected:
            # Score the full participant before perturbing any content.
            item = context.dataset[context.dataset.subject_ids.index(subject_id)]
            batch = collate_subjects_packed([item])
            batch = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            engine = SubjectIG(context.model, batch, args.chunk_size)
            with torch.no_grad():
                original_logit = float(engine.score(engine.features, engine.scalars))
            probability = float(torch.sigmoid(torch.tensor(original_logit)))
            reference = context.predictions.loc[subject_id]
            predicted = int(probability >= float(reference.threshold))
            if (
                int(reference.label) != int(item["label"])
                or int(reference.predicted) != predicted
                or abs(probability - float(reference.probability)) > 5e-4
            ):
                raise ValueError(f"Original prediction differs for subject {subject_id}")
            group = (
                ("TP" if predicted else "FN")
                if int(item["label"])
                else ("FP" if predicted else "TN")
            )
            ordered = _ordered_rows(context.frame, subject_id)
            if len(ordered) != len(engine.images):
                raise ValueError("Packed input and manifest differ")
            for content_id, content_rows in ordered.groupby("content_id", sort=True):
                # Keep page indices when pooling a content's recording-level events.
                content_id = str(content_id)
                originals: dict[int, np.ndarray] = {}
                event_lists = {0: [], 1: [], 2: []}
                for record in content_rows.itertuples():
                    key = (subject_id, str(record.observation_id))
                    observation = raw.get(key)
                    if (
                        observation is None
                        or str(observation["content_id"]) != content_id
                        or int(observation["label"]) != int(record.label)
                        or int(observation["segment_index"]) != int(record.segment_index)
                    ):
                        raise ValueError(f"Raw content/recording differs: {key}")
                    with np.load(record.resolved_tensor_path) as payload:
                        image = payload["image"].copy()
                    events = extract_events(observation, int(record.packed_index))
                    check_reconstruction(observation, events, image)
                    if not torch.equal(
                        torch.as_tensor(normalize_image(image, context.image_stats), device=device),
                        engine.images[int(record.packed_index)],
                    ):
                        raise ValueError(f"Normalized map differs: {key}")
                    originals[int(record.packed_index)] = image
                    for channel in range(3):
                        event_lists[channel].extend(events[channel])
                    audit_rows.append(
                        {
                            "subject_id": subject_id,
                            "fold": context.fold,
                            "content_id": content_id,
                            "observation_id": key[1],
                            "raw_map_exact": True,
                            "event_masks_exact": True,
                        }
                    )
                for channel, events in event_lists.items():
                    # An empty removal must leave the participant logit unchanged.
                    identity = _removed_logit(
                        engine, originals, events, np.array([], int), channel, context.image_stats
                    )
                    if abs(identity - original_logit) > 1e-6:
                        raise ValueError("Zero-event removal changed the logit")
                    for condition in CONDITIONS[channel]:
                        threshold = lookup.get((content_id, channel))
                        target, control = event_pools(events, condition, threshold)
                        # Seed each participant/content/channel/condition independently.
                        digest = int.from_bytes(
                            hashlib.sha256(content_id.encode()).digest()[:4], "little"
                        )
                        seed = np.random.SeedSequence(
                            [
                                args.seed,
                                subject_id,
                                digest,
                                channel,
                                CONDITIONS[channel].index(condition),
                            ]
                        )
                        rng = np.random.default_rng(seed)
                        successful = 0
                        for repetition in range(args.repetitions):
                            base = {
                                "fold": context.fold,
                                "subject_id": subject_id,
                                "group": group,
                                "label": int(item["label"]),
                                "content_id": content_id,
                                "channel": channel,
                                "condition": condition,
                                "repetition": repetition,
                                "n_target_available": len(target),
                                "n_control_available": len(control),
                                "original_logit": original_logit,
                            }
                            if min(len(target), len(control)) < args.events_per_trial:
                                # Exclude insufficient pairs rather than assigning a zero effect.
                                trial_rows.append({**base, "status": "insufficient_events"})
                                continue
                            # Match event counts; sample without replacement in each pool.
                            chosen = rng.choice(target, args.events_per_trial, replace=False)
                            matched = rng.choice(control, args.events_per_trial, replace=False)
                            target_delta = original_logit - _removed_logit(
                                engine, originals, events, chosen, channel, context.image_stats
                            )
                            control_delta = original_logit - _removed_logit(
                                engine, originals, events, matched, channel, context.image_stats
                            )
                            # Positive deltas indicate a decrease in the positive-class logit.
                            # Excess is the within-trial target-minus-control difference.
                            trial_rows.append(
                                {
                                    **base,
                                    "status": "matched",
                                    "target_delta": target_delta,
                                    "control_delta": control_delta,
                                    "excess": target_delta - control_delta,
                                    "target_indices": json.dumps(
                                        [
                                            [events[i].observation_id, events[i].index]
                                            for i in chosen
                                        ]
                                    ),
                                    "control_indices": json.dumps(
                                        [
                                            [events[i].observation_id, events[i].index]
                                            for i in matched
                                        ]
                                    ),
                                }
                            )
                            successful += 1
                        coverage_rows.append(
                            {
                                "fold": context.fold,
                                "subject_id": subject_id,
                                "group": group,
                                "content_id": content_id,
                                "channel": channel,
                                "condition": condition,
                                "successful_repetitions": successful,
                            }
                        )
            context.dataset.cache.items.clear()
            print(f"Fold {context.fold}, subject {subject_id}: event removal complete", flush=True)
        # Average repetitions within content; ADHD then averages available
        # contents equally. Keep Dyslexia reading tasks separate.
        trials = pd.DataFrame(trial_rows)
        trials.to_csv(staging / "trials.csv", index=False)
        pd.DataFrame(coverage_rows).to_csv(staging / "coverage.csv", index=False)
        pd.DataFrame(audit_rows).to_csv(staging / "reconstruction_audit.csv", index=False)
        matched = trials.loc[trials.status == "matched"]
        if not matched.empty:
            content = matched.groupby(
                ["fold", "subject_id", "group", "content_id", "channel", "condition"],
                as_index=False,
            )[["target_delta", "control_delta", "excess"]].mean()
            content.to_csv(staging / "content_means.csv", index=False)
            if dataset_name == "adhd":
                content.groupby(
                    ["fold", "subject_id", "group", "channel", "condition"], as_index=False
                )[["target_delta", "control_delta", "excess"]].mean().to_csv(
                    staging / "subject_means.csv", index=False
                )
            else:
                content.rename(columns={"content_id": "task"}).to_csv(
                    staging / "subject_task_means.csv", index=False
                )
        if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != context.checkpoint_sha256:
            raise ValueError("Checkpoint changed during removal")
        metadata = {
            "status": "complete",
            "method": "count_matched_event_removal",
            "dataset": dataset_name,
            "fold": context.fold,
            "subjects": selected,
            "mode": context.mode,
            "dataset_fingerprint": context.frame.attrs["dataset_fingerprint"],
            "threshold_policy": (
                "published_training_medians"
                if context.mode == "new-data"
                else "recomputed_training_medians"
            ),
            "checkpoint_sha256": context.checkpoint_sha256,
            "source_sha256": _source_sha256(args.source),
            "events_per_trial": args.events_per_trial,
            "repetitions": args.repetitions,
            "seed": args.seed,
            "target": "participant_positive_class_logit",
            "scalar_policy": "unchanged",
            "other_maps_policy": "unchanged",
            "content_policy": "one content perturbed at a time",
        }
        (staging / "run_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(args.output)
    return metadata
