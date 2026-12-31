"""Manuscript training profiles for the five binary classification tasks."""

from __future__ import annotations

import json
from pathlib import Path

_PROFILE_FILE = Path(__file__).with_name("profiles.json")
PROFILES = json.loads(_PROFILE_FILE.read_text(encoding="utf-8"))


def profile_for(task: str) -> dict:
    """Return an independent copy of one task's parameters."""
    if task not in PROFILES:
        raise ValueError(f"Unknown task: {task}")
    return dict(PROFILES[task])
