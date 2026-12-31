"""ASD right/left transition representation; no reading-line assumptions."""

import numpy as np

from . import OUT_SIZE
from .asd_schema import ASD_SCALAR_FEATURES
from .event_features import Bounds, add_gaussian, map_point, _line_mask


def build_asd_representation(events, width, height):
    """Build ASD fixation and horizontal-transition maps, geometric scalar features and event-quality counts."""
    bounds = Bounds(0, 0, width, height)
    image = np.zeros((3, OUT_SIZE, OUT_SIZE), np.float32)
    fix = [e for e in events if e["category"] == "Fixation"]
    sac = [e for e in events if e["category"] == "Saccade"]
    right, left = [], []
    vertical = stationary = 0
    for event in fix:
        add_gaussian(image[0], map_point(event["x"], event["y"], bounds),
                     float(np.log1p(event["duration_ms"])))
    for first, second in zip(fix, fix[1:]):
        if first["chain"] != second["chain"]:
            continue
        dx, dy = second["x"] - first["x"], second["y"] - first["y"]
        if dx == 0:
            vertical += int(dy != 0)
            stationary += int(dy == 0)
            continue
        amplitude = float(np.hypot(dx, dy) / bounds.diagonal)
        (right if dx > 0 else left).append(amplitude)
        image[1 if dx > 0 else 2] += _line_mask(
            map_point(first["x"], first["y"], bounds),
            map_point(second["x"], second["y"], bounds))
    fd = [e["duration_ms"] for e in fix]
    sd = [e["duration_ms"] for e in sac]
    sa = [np.hypot(e["end_x"] - e["start_x"], e["end_y"] - e["start_y"]) / bounds.diagonal for e in sac]
    mean = lambda values: float(np.mean(values)) if len(values) else 0.0
    std = lambda values: float(np.std(values)) if len(values) else 0.0
    recording_duration = max(0, fix[-1]["end_ms"] - fix[0]["start_ms"]) if fix else 0
    scalars = dict(zip(ASD_SCALAR_FEATURES, [
        float(np.log1p(recording_duration)), float(np.log1p(len(fix))), float(np.log1p(sum(fd))),
        mean(fd), std(fd), mean(sd), std(sd), mean(sa), std(sa),
        len(left) / (len(left) + len(right)) if left or right else 0.0,
        mean(right), mean(left),
    ]))
    qc = {"fixation_kept": len(fix), "saccades_kept": len(sac),
          "rightward_transitions": len(right), "leftward_transitions": len(left),
          "vertical_transitions_excluded": vertical,
          "stationary_transitions_excluded": stationary,
          "measurement_valid_fixations": len(fix),
          "empty_fixations": int(not fix), "empty_saccades": int(not sac)}
    return image, scalars, qc
