"""Map schema metadata for the supported dataset representations."""

from .asd_schema import ASD_METADATA


def metadata(mode: str):
    """Return the declared metadata for an explicitly selected map representation."""
    if mode == "asd_all_valid_horizontal_c3":
        return dict(ASD_METADATA, image_channels=3, off_aoi_definition="not_used_no_aoi_filter")
    if mode == "dyslexia_all_valid_horizontal_c3":
        schema = metadata("adhd_all_valid_horizontal_c3")
        schema.update(representation_version=7, representation_name="dyslexia_all_valid_horizontal_c3")
        return schema
    common = {
        "c2_definition": "progression_transition_count",
        "c3_definition": "regression_transition_count",
        "off_aoi_definition": "measurement_valid_and_screen_inside_and_not_text_aoi",
    }
    if mode == "adhd_all_valid_horizontal_c3":
        return dict(common, representation_version=6, representation_name="adhd_all_valid_horizontal_c3",
            image_channels=3, c1_definition="fixed_gaussian_log1p_all_measurement_valid_fixation_duration",
            c2_definition="all_valid_rightward_transition_count",
            c3_definition="all_valid_leftward_transition_count")
    raise ValueError(f"Unknown representation mode: {mode}")


def frame_channels(frame):
    """Determine the map channel count from manifest metadata."""
    if "image_channels" not in frame:
        raise ValueError("Manifest missing image_channels")
    values = frame.image_channels.unique()
    if len(values) != 1 or values[0] != 3:
        raise ValueError("Expected three map channels")
    return int(values[0])
