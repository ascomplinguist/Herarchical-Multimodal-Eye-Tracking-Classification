"""Read right-eye ASD samples, with recording boundaries and provenance.

CSV filenames identify exports, not people. Never join across separators or
infer labels for unidentified participants. All line numbers include the header.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TIME = "RecordingTime [ms]"
CATEGORY = "Category Right"
INDEX = "Index Right"
X = "Point of Regard Right X [px]"
Y = "Point of Regard Right Y [px]"
REQUIRED = {"Participant", "Trial", "Stimulus", TIME, CATEGORY, INDEX, X, Y}


def number(value):
    """Parse a finite numeric value, returning None for invalid or nonfinite input."""
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


@dataclass
class Recording:
    """Store one ASD recording and its source metadata."""
    recording_id: str
    participant: str
    trial: str
    stimulus: str
    source_file: str
    source_sha256: str
    first_line: int
    last_line: int
    # (absolute time, right category, right index, right x, right y).
    samples: list[tuple] = field(default_factory=list)
    status: str = "candidate"
    retained_id: str = ""
    label: int | None = None
    observation_id: str = ""

    @property
    def key(self):
        """Return the participant, trial and stimulus key identifying a recording context."""
        return self.participant, self.trial, self.stimulus


def load_recordings(source: Path):
    """Read ASD labels and right-eye exports, preserve recording boundaries and assign initial status flags."""
    metadata_path = source / "Metadata_Participants.csv"
    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        metadata = list(csv.DictReader(stream))
    labels = {}
    for row in metadata:
        subject = str(int(row["ParticipantID"]))
        if subject in labels or row["Class"].strip() not in {"ASD", "TD"}:
            raise ValueError("ASD metadata must have unique IDs and ASD/TD classes")
        labels[subject] = int(row["Class"].strip() == "ASD")
    if not labels:
        raise ValueError("Empty ASD metadata")
    recordings, sources = [], []
    paths = sorted((source / "Eye-tracking Output").glob("*.csv"),
                   key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name))
    if not paths:
        raise ValueError("No ASD eye-tracking CSVs")
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(source).as_posix()
        current = None
        block = 0
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            missing = REQUIRED - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{relative}: missing columns {sorted(missing)}")
            row_count = 0
            for line, row in enumerate(reader, 2):
                row_count += 1
                participant = row["Participant"].strip()
                if participant.isdigit():
                    participant = str(int(participant))
                key = participant, row["Trial"].strip(), row["Stimulus"].strip()
                category = row[CATEGORY].strip()
                timestamp = number(row[TIME])
                backward = (current is not None and current.samples and timestamp is not None
                            and timestamp < current.samples[-1][0])
                if current is None or current.key != key or category == "Separator" or backward:
                    block += 1
                    current = Recording(f"{path.stem}_b{block:04d}", *key,
                                        relative, digest, line, line)
                    recordings.append(current)
                current.last_line = line
                if category == "Separator":
                    continue
                if timestamp is None:
                    # Retain an explicit exclusion for this row and cut continuity.
                    invalid = Recording(f"{path.stem}_line{line}", *key, relative,
                                        digest, line, line, status="invalid_timestamp")
                    recordings.append(invalid)
                    if current.first_line == line and not current.samples:
                        recordings.remove(current)
                    else:
                        current.last_line = line - 1
                    current = None
                    continue
                current.samples.append((timestamp, category, row[INDEX].strip(),
                                        number(row[X]), number(row[Y])))
        sources.append({"source_file": relative, "sha256": digest, "data_rows": row_count})
        print(f"ASD read {path.name}: {row_count} rows", flush=True)
    sources.append({"source_file": metadata_path.name,
                    "sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
                    "data_rows": len(metadata)})
    for rec in recordings:
        rec.label = labels.get(rec.participant)
        if rec.status != "candidate":
            continue
        if rec.label is None:
            rec.status = "unidentified_or_unmapped"
        elif Path(rec.stimulus).suffix.lower() not in {".avi", ".jpg", ".jpeg", ".png", ".mp4", ".bmp", ".wmv"}:
            rec.status = "missing_stimulus"
        elif not rec.samples:
            rec.status = "empty_recording"
    return recordings, labels, sources


def deduplicate(recordings):
    """Mark exact ordered right-eye input replicas within the same participant, trial and stimulus.
    
    Original implementation notes:
    Deduplicate only identical ORDERED right-eye inputs within an exact key.
    
    No subset matching, no automatic overlap exclusions. AOI is unused by this
    representation; equality here means model input equivalence, not full exports.
    """
    seen = {}
    decisions = []
    for rec in recordings:
        if rec.status != "candidate":continue
        digest = hashlib.sha256(repr(rec.samples).encode()).hexdigest()
        key = (rec.key, digest)
        if key in seen and rec.samples == seen[key].samples:
            rec.status = "duplicate_input_replica"
            rec.retained_id = seen[key].recording_id
            decisions.append(dict(recording_id=rec.recording_id,
                related_recording_id=rec.retained_id, decision=rec.status,
                compared_fields="timestamp,category_right,index_right,x_right,y_right; ordered; same participant/trial/stimulus"))
        else:seen[key] = rec
    return decisions


def extract_events(rec: Recording, width: float, height: float):
    """Aggregate labeled right-eye samples into events without bridging invalid samples, blinks, conflicts or gaps.
    
    Original implementation notes:
    Build events without bridging blinks, conflicts, missing gaze or gaps.
    """
    samples = []
    duplicates = conflicts = 0
    i = 0
    while i < len(rec.samples):
        j = i + 1
        while j < len(rec.samples) and rec.samples[j][0] == rec.samples[i][0]:
            j += 1
        unique = set(rec.samples[i:j])
        if len(unique) == 1:
            samples.append(rec.samples[i])
            duplicates += j - i - 1
        else:
            samples.append((rec.samples[i][0], "Conflict", "", None, None))
            conflicts += j - i
        i = j
    differences = np.diff([s[0] for s in samples])
    positive = differences[differences > 0]
    interval = float(np.median(positive)) if len(positive) else 20.0
    events = []
    current = None
    chain = 0
    invalid = gaps = valid_samples = 0
    for i, (time, category, index, x, y) in enumerate(samples):
        if i and time - samples[i - 1][0] > 3 * interval:
            chain += 1
            gaps += 1
            current = None
        valid = (category in {"Fixation", "Saccade"} and index not in {"", "-"}
                 and x is not None and y is not None and (x, y) != (0, 0)
                 and 0 <= x <= width and 0 <= y <= height)
        if not valid:
            invalid += 1
            chain += 1
            current = None
            continue
        valid_samples += 1
        delta = samples[i + 1][0] - time if i + 1 < len(samples) else interval
        duration = delta if 0 < delta <= 3 * interval else interval
        if current is None or (current["category"], current["index"]) != (category, index):
            current = {"category": category, "index": index, "chain": chain,
                       "start_ms": time, "end_ms": time, "duration_ms": 0.0,
                       "weighted_x": 0.0, "weighted_y": 0.0,
                       "start_x": x, "start_y": y, "end_x": x, "end_y": y,
                       "sample_count": 0}
            events.append(current)
        current["duration_ms"] += duration
        current["weighted_x"] += x * duration
        current["weighted_y"] += y * duration
        current["end_ms"] = time + duration
        current["end_x"], current["end_y"] = x, y
        current["sample_count"] += 1
    for event in events:
        event["x"] = event.pop("weighted_x") / event["duration_ms"]
        event["y"] = event.pop("weighted_y") / event["duration_ms"]
    qc = {"sample_total": len(rec.samples), "sample_kept": valid_samples,
          "sample_rejected": len(rec.samples) - valid_samples - duplicates,
          "invalid_time_points": invalid, "duplicate_samples": duplicates,
          "conflicting_samples": conflicts, "sampling_interval_ms": interval,
          "sampling_interval_fallback": int(not len(positive)), "sampling_gaps": gaps}
    return events, qc
