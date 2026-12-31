"""Subject-level model and training code for the current three-map datasets."""

REPRESENTATION_VERSION = 6
REPRESENTATION_NAME = "adhd_all_valid_horizontal_c3"
IMAGE_CHANNELS = 3
SCALAR_SCHEMA_VERSION = 1
STRUCTURE_SCHEMA_VERSION = 2
OUT_SIZE = 224
GAUSSIAN_SIGMA = 2.0
GAUSSIAN_TRUNCATE = 3.0

SCALAR_FEATURES = (
    "log1p_recording_duration_ms",
    "log1p_fixation_count",
    "log1p_total_fixation_duration_ms",
    "mean_fixation_duration_ms",
    "std_fixation_duration_ms",
    "mean_saccade_duration_ms",
    "std_saccade_duration_ms",
    "mean_saccade_amplitude_roi",
    "std_saccade_amplitude_roi",
    "regression_fraction",
    "mean_progression_amplitude_roi",
    "mean_regression_amplitude_roi",
)

