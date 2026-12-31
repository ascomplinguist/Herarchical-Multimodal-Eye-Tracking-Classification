"""Explicit schema for horizontal ASD gaze transitions (not reading direction)."""

from . import SCALAR_FEATURES

ASD_SCALAR_FEATURES = (*SCALAR_FEATURES[:9], "leftward_fraction",
                       "mean_rightward_amplitude_roi", "mean_leftward_amplitude_roi")
ASD_METADATA = {
    "representation_version": 8,
    "scalar_schema_version": 2,
    "representation_name": "asd_all_valid_horizontal_c3",
    "c1_definition": "fixed_gaussian_log1p_all_measurement_valid_fixation_duration",
    "c2_definition": "all_valid_rightward_transition_count",
    "c3_definition": "all_valid_leftward_transition_count",
    "eye_policy": "right_only",
    "duration_method": "next_sample_interval_terminal_median_gap_factor_3_fallback_20ms",
    "segment_definition": "independent_recording_of_same_stimulus",
}


def asd_metadata(version):
    """Return metadata for a supported ASD representation version."""
    if int(version) == 8:return ASD_METADATA
    raise ValueError("ASD requires representation v8")


def scalar_features(frame):
    """Select the scalar feature order for a manifest containing one known dataset."""
    values = frame.dataset.astype(str).unique()
    if len(values) != 1 or values[0] not in {"asd", "dyslexia", "adhd"}:
        raise ValueError("Expected one known dataset")
    return ASD_SCALAR_FEATURES if values[0] == "asd" else SCALAR_FEATURES
