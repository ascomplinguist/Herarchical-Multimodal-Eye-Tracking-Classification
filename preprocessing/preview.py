"""Optional PNG previews of map tensors for visual inspection."""

from pathlib import Path

import cv2
import numpy as np


def _preview(channel: np.ndarray) -> np.ndarray:
    """Scale positive map values by their 99th percentile for display."""
    values = channel[channel > 0]
    scale = float(np.percentile(values, 99)) if values.size else 1.0
    return np.rint(np.clip(channel / max(scale, 1e-6), 0, 1) * 255).astype(np.uint8)


def save_map_previews(image: np.ndarray, directory: Path, stem: str) -> None:
    """Save channel and RGB previews without changing the model tensor."""
    directory.mkdir(exist_ok=True)
    channels = [_preview(channel) for channel in image]
    for index, channel in enumerate(channels, 1):
        if not cv2.imwrite(str(directory / f"{stem}_C{index}.png"), channel):
            raise OSError(f"Could not save preview for {stem} channel {index}")
    rgb = cv2.cvtColor(np.stack(channels[:3], axis=-1), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(directory / f"{stem}_RGB.png"), rgb):
        raise OSError(f"Could not save RGB preview for {stem}")
