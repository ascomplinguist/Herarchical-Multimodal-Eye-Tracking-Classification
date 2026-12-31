"""Generate auditable ASD maps, geometric scalars and fixation-sequence sidecars."""

from pathlib import Path
from collections import Counter
import argparse, hashlib, json
import numpy as np
import pandas as pd
from .adapters.asd import load_recordings, deduplicate, extract_events
from .asd_schema import ASD_SCALAR_FEATURES
from .map_schema import metadata as map_metadata
from .representation_asd import build_asd_representation
from .representation_reading import tensor_sha256
from .sequence import FEATURES, SCHEMA_VERSION, build_chains, array_digest, load_arrays
from . import GAUSSIAN_SIGMA, OUT_SIZE, STRUCTURE_SCHEMA_VERSION
from .output import staged_outputs
from .preview import save_map_previews


def event_chains(events, width, height):
    """Build fixation sequences while preserving sample-level interruptions."""
    chains = []
    group = []
    previous = None
    for e in (e for e in events if e["category"] == "Fixation"):
        if group and e["chain"] != previous:
            chains.extend(build_chains(pd.DataFrame(group), width, height))
            group = []
        group.append(e)
        previous = e["chain"]
    if group:
        chains.extend(build_chains(pd.DataFrame(group), width, height))
    return chains


def prepare_asd(
    source, output, sequence_output=None, width=1280.0, height=1024.0, save_previews=False
):
    """Build ASD maps, scalars and aligned sequence sidecars from right-eye samples.

    Save exclusion and provenance records alongside the model inputs.
    """
    from .data import validate_manifest
    from .sequence import attach_sequences

    # Resolve paths before checking that source and outputs are disjoint.
    source = Path(source).resolve()
    output = Path(output).resolve()
    # The public entry point moves the sibling sequence output under sequences/.
    sequence_output = (
        Path(sequence_output).resolve()
        if sequence_output
        else output.with_name(output.name + "_sequences")
    )
    if not np.isfinite([width, height]).all() or min(width, height) <= 0:
        raise ValueError("Invalid dimensions")
    paths = [source, output, sequence_output]
    if any(
        a == b or a in b.parents or b in a.parents
        for i, a in enumerate(paths)
        for b in paths[i + 1 :]
    ):
        raise ValueError("Source and outputs must be disjoint directories")
    if output.exists() or sequence_output.exists():
        raise FileExistsError("Choose new output directories")
    recordings, labels, sources = load_recordings(source)
    # Deduplicate exact inputs only within the same participant/trial/stimulus.
    decisions = deduplicate(recordings)
    print("ASD recording status:", dict(Counter(r.status for r in recordings)), flush=True)
    # Publish map and sequence outputs together after validation succeeds.
    with staged_outputs(output, sequence_output) as (staging, seqstage):
        (staging / "tensors").mkdir()
        (seqstage / "sequences").mkdir()
        # Assign stable IDs to exact stimulus strings; do not merge filename aliases.
        stimuli = sorted({r.stimulus for r in recordings if r.status == "candidate"})
        content_map = {s: f"s{i+1:03d}" for i, s in enumerate(stimuli)}
        rows = []
        qc_rows = []
        seq_rows = []
        for rec in recordings:
            # Keep rejected and duplicate segments in the audit, outside model inputs.
            if rec.status != "candidate":
                continue
            events, sample_qc = extract_events(rec, width, height)
            image, scalars, event_qc = build_asd_representation(events, width, height)
            if event_qc["empty_fixations"]:
                rec.status = "no_valid_fixations"
                continue
            # Retain event interruptions as separate chains in the sidecar.
            chains = event_chains(events, width, height)
            values = np.concatenate(chains)
            offsets = np.r_[0, np.cumsum([len(c) for c in chains])].astype(np.int64)
            if len(values) != event_qc["fixation_kept"]:
                raise ValueError("Sequence/map fixation count mismatch")
            rec.status = "retained"
            rec.observation_id = "r" + rec.recording_id
            cid = content_map[rec.stimulus]
            sid = int(rec.participant)
            # Relative tensor paths allow the generated dataset to be moved.
            rel = f"tensors/asd_{sid}_{rec.observation_id}.npz"
            np.savez_compressed(staging / rel, image=image)
            # Preview scaling affects display only.
            if save_previews:
                save_map_previews(image, staging / "previews", f"asd_{sid}_{rec.observation_id}")
            meta = dict(
                dataset="asd",
                subject_id=sid,
                observation_id=rec.observation_id,
                content_id=cid,
                label=rec.label,
                stratify_label=rec.label,
                recording_id=rec.recording_id,
                stimulus=rec.stimulus,
                trial=rec.trial,
                recording_start_ms=rec.samples[0][0],
                recording_end_ms=rec.samples[-1][0],
                source_file=rec.source_file,
                source_first_line=rec.first_line,
                source_last_line=rec.last_line,
                source_sha256=rec.source_sha256,
            )
            rows.append(
                dict(
                    **meta,
                    tensor_path=rel,
                    tensor_sha256=tensor_sha256(image),
                    **map_metadata("asd_all_valid_horizontal_c3"),
                    structure_schema_version=STRUCTURE_SCHEMA_VERSION,
                    scalar_feature_order="|".join(ASD_SCALAR_FEATURES),
                    gaussian_sigma_px=GAUSSIAN_SIGMA,
                    output_size=OUT_SIZE,
                    roi_definition=f"fixed_screen_{width:g}x{height:g}",
                    screen_width=width,
                    screen_height=height,
                    **scalars,
                )
            )
            qc_rows.append(dict(**meta, **sample_qc, **event_qc, chain_count=len(chains)))
            seqrel = f"sequences/asd_{sid}_{rec.observation_id}.npz"
            np.savez_compressed(seqstage / seqrel, values=values, chain_offsets=offsets)
            digest = array_digest(values, offsets)
            load_arrays(seqstage / seqrel, digest)
            seq_rows.append(
                dict(
                    subject_id=sid,
                    observation_id=rec.observation_id,
                    content_id=cid,
                    label=rec.label,
                    tensor_sha256=rows[-1]["tensor_sha256"],
                    sequence_path=seqrel,
                    sequence_sha256=digest,
                    sequence_length=len(values),
                    chain_count=len(chains),
                    sequence_schema_version=SCHEMA_VERSION,
                    sequence_feature_order="|".join(FEATURES),
                )
            )
            if len(rows) % 200 == 0:
                print("ASD generated", len(rows), "observations", flush=True)
        if not rows:
            raise ValueError("No valid labeled ASD recordings")
        # Keep recording order stable when assigning segment indices.
        f = pd.DataFrame(rows).sort_values(
            ["subject_id", "content_id", "source_file", "source_first_line"], kind="stable"
        )
        g = f.groupby(["subject_id", "content_id"])
        f["segment_index"] = g.cumcount()
        f["segment_count"] = g.observation_id.transform("size")
        # Drop globally absent contents without renumbering retained stimulus IDs.
        order = sorted(f.content_id.unique())
        dictionary = pd.DataFrame(
            [
                dict(content_id=content_map[s], stimulus=s)
                for s in stimuli
                if content_map[s] in order
            ]
        ).sort_values("content_id")
        dictionary.to_csv(staging / "stimulus_dictionary.csv", index=False)
        (staging / "content_order.json").write_text(
            json.dumps(
                dict(
                    content_ids=order,
                    policy="exact_stimulus_string; fixed positions; missing contents zero",
                ),
                indent=2,
            )
        )
        f.to_csv(staging / "manifest.csv", index=False)
        # Index recordings by content without averaging their maps or features.
        contents = []
        for (sid, cid), z in f.groupby(["subject_id", "content_id"]):
            contents.append(
                dict(
                    dataset="asd",
                    subject_id=sid,
                    content_id=cid,
                    label=int(z.label.iloc[0]),
                    stratify_label=int(z.label.iloc[0]),
                    segment_count=len(z),
                    observation_ids="|".join(z.observation_id),
                    tensor_paths="|".join(z.tensor_path),
                )
            )
        pd.DataFrame(contents).to_csv(staging / "contents.csv", index=False)
        keys = f[["subject_id", "observation_id", "segment_index", "segment_count"]]
        q = pd.DataFrame(qc_rows).merge(
            keys, on=["subject_id", "observation_id"], validate="one_to_one"
        )
        q.to_csv(staging / "qc.csv", index=False)
        seq = pd.DataFrame(seq_rows).merge(
            keys[["subject_id", "observation_id", "segment_index"]],
            on=["subject_id", "observation_id"],
            validate="one_to_one",
        )
        seq.to_csv(seqstage / "manifest.csv", index=False)
        # Include excluded segments in the audit.
        audit = []
        for r in recordings:
            audit.append(
                dict(
                    recording_id=r.recording_id,
                    participant=r.participant,
                    trial=r.trial,
                    stimulus=r.stimulus,
                    source_file=r.source_file,
                    source_first_line=r.first_line,
                    source_last_line=r.last_line,
                    source_sha256=r.source_sha256,
                    sample_count=len(r.samples),
                    status=r.status,
                    related_recording_id=r.retained_id,
                    observation_id=r.observation_id,
                )
            )
        a = pd.DataFrame(audit)
        a.to_csv(staging / "recording_audit.csv", index=False)
        a[a.status != "retained"].to_csv(staging / "exclusions.csv", index=False)
        pd.DataFrame(
            decisions,
            columns=["recording_id", "related_recording_id", "decision", "compared_fields"],
        ).to_csv(staging / "deduplication.csv", index=False)
        pd.DataFrame(sources).to_csv(staging / "sources.csv", index=False)
        # Zero coverage means no retained segment, not a zero-valued map.
        coverage = []
        count = f.groupby(["subject_id", "content_id"]).size()
        for sid in sorted(map(int, labels)):
            for cid in order:
                coverage.append(
                    dict(subject_id=sid, content_id=cid, segments=int(count.get((sid, cid), 0)))
                )
        pd.DataFrame(coverage).to_csv(staging / "coverage.csv", index=False)
        validated = validate_manifest(staging / "manifest.csv", "asd")
        fingerprint = validated.attrs["dataset_fingerprint"]
        source_hash = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
        policy = dict(
            invalid_fixation="break",
            invalid_sample="break",
            blink="break",
            sampling_gap="greater_than_3_times_median_positive_sample_interval",
            nonincreasing_onset="break",
            overlapping_fixations="break",
            aoi_filter=False,
            recording_boundary="always_break",
        )
        metadata = dict(
            dataset="asd",
            source=str(source),
            source_sha256=source_hash,
            map_manifest=str(output / "manifest.csv"),
            map_dataset_fingerprint=fingerprint,
            sequence_schema_version=SCHEMA_VERSION,
            sequence_feature_order=list(FEATURES),
            chain_policy=policy,
            subjects=int(f.subject_id.nunique()),
            observations=len(f),
            events=int(seq.sequence_length.sum()),
            chains=int(seq.chain_count.sum()),
        )
        (seqstage / "metadata.json").write_text(json.dumps(metadata, indent=2))
        attached = attach_sequences(validated, seqstage / "manifest.csv")
        if len(attached) != len(f):
            raise AssertionError("Missing attached observations")
        verification = dict(
            subjects=int(f.subject_id.nunique()),
            observations=len(f),
            contents=len(order),
            events=metadata["events"],
            chains=metadata["chains"],
            tensor_shape=[3, OUT_SIZE, OUT_SIZE],
            all_maps_validated=True,
            all_sequences_validated=True,
            all_event_counts_match_maps=True,
            content_counts=f.groupby("subject_id").content_id.nunique().describe().to_dict(),
            segment_counts=f.groupby("subject_id").size().describe().to_dict(),
            classes=f[["subject_id", "label"]].drop_duplicates().label.value_counts().to_dict(),
            excluded_subject_ids=sorted(set(map(int, labels)) - set(f.subject_id)),
            recording_status_counts=dict(Counter(r.status for r in recordings)),
            dataset_fingerprint=fingerprint,
        )
        provenance = dict(
            source=str(source),
            source_sha256=source_hash,
            source_files=sources,
            screen_width=width,
            screen_height=height,
            generation="raw_right_eye_samples_to_shared_events_maps_scalars_sequences",
            deduplication="exact_ordered_right_eye_input_equivalence_within_same_participant_trial_stimulus_only",
            aoi_policy="not_used_by_any_feature; differing_AOI_labels_do_not_change_inputs",
            stimulus_policy="exact_source_stimulus_strings; no_unverified_alias_merges",
            limitations="Recording blocks are export boundaries, not proven independent presentations. Durations estimated from sample support.",
        )
        for stage in [staging, seqstage]:
            (stage / "verification.json").write_text(json.dumps(verification, indent=2))
        (staging / "provenance.json").write_text(json.dumps(provenance, indent=2))
        (staging / "summary.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    return output / "manifest.csv"


def main():
    """Parse ASD core arguments and generate map and sequence outputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sequence-out", type=Path)
    p.add_argument("--screen-width", type=float, default=1280.0)
    p.add_argument("--screen-height", type=float, default=1024.0)
    p.add_argument(
        "--save-previews", action="store_true", help="Save PNG map previews for visual inspection"
    )
    a = p.parse_args()
    prepare_asd(
        a.source,
        a.out,
        a.sequence_out,
        a.screen_width,
        a.screen_height,
        save_previews=a.save_previews,
    )


if __name__ == "__main__":
    main()
