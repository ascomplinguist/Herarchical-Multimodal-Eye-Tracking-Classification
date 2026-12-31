"""Fit the paper's standard scalar normalization from training data only."""

from __future__ import annotations

import numpy as np


def configure_scalar_scaling(frame):
    """Mark standard scaling without changing the dataset fingerprint."""
    frame.attrs['scalar_scaling'] = 'standard'
    return frame


def scalar_parameters(values):
    """Estimate feature means and standard deviations from training values."""
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('Empty or non-finite training scalar values')
    center, scale = values.mean(0), values.std(0)
    scale[scale < 1e-6] = 1.0
    return center.astype(np.float32), scale.astype(np.float32)
