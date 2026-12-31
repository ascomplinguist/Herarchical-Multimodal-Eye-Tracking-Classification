"""Build the three current reading maps and scalar features."""
from __future__ import annotations
import numpy as np
from .event_features import (
    Bounds, add_gaussian, map_point, inside, tensor_sha256,
    build_representation as build_v1, _line_mask,
)


def build_representation(fixations, saccades, bounds, mode="adhd_all_valid_horizontal_c3"):
    """Build three full-screen fixation and horizontal-transition maps with quality counts."""
    from .map_schema import metadata
    metadata(mode)
    first_three, scalars, qc = build_v1(fixations, saccades, bounds)
    values = [fixations[c].to_numpy(dtype=float) for c in ['x','y','duration_ms','start_ms','end_ms']]
    x,y,duration,start,end = values
    finite = np.isfinite(np.stack(values)).all(axis=0)
    valid_time = (duration >= 0) & (end >= start)
    screen_inside = np.array([inside(a,b,bounds) for a,b in zip(x,y)],dtype=bool)
    aoi = fixations.valid_aoi.fillna(False).astype(bool).to_numpy()
    measurement_valid = finite & valid_time & screen_inside
    off_aoi = measurement_valid & ~aoi
    qc.update(
        measurement_valid_fixations=int(measurement_valid.sum()),
        measurement_invalid_fixations=int((~measurement_valid).sum()),
        off_aoi_valid_fixations=int(off_aoi.sum()),
        off_aoi_valid_duration_ms=float(duration[off_aoi].sum()),
        nonfinite_fixations=int((~finite).sum()),
        invalid_time_fixations=int((finite & ~valid_time).sum()),
        outside_screen_fixations=int((finite & ~screen_inside).sum()),
    )
    first_three[0].fill(0)
    for i in np.flatnonzero(measurement_valid):
        add_gaussian(first_three[0],map_point(x[i],y[i],bounds),float(np.log1p(duration[i])))
    first_three[1:].fill(0)
    right = left = vertical = stationary = 0
    off_aoi_transitions = 0
    for i in range(len(fixations)-1):
        # Only consecutive original events: never bridge invalid samples.
        if not (measurement_valid[i] and measurement_valid[i+1]):
            continue
        dx = x[i+1]-x[i]
        if dx == 0:
            if y[i+1] != y[i]: vertical += 1
            else: stationary += 1
            continue
        channel = 1 if dx > 0 else 2
        first_three[channel] += _line_mask(map_point(x[i],y[i],bounds),map_point(x[i+1],y[i+1],bounds))
        right += int(dx > 0); left += int(dx < 0)
        off_aoi_transitions += int(not (aoi[i] and aoi[i+1]))
    qc.update(rightward_transitions=right,leftward_transitions=left,
        vertical_transitions_excluded=vertical,stationary_transitions_excluded=stationary,
        horizontal_transitions_with_off_aoi_endpoint=off_aoi_transitions)
    return first_three,scalars,qc
