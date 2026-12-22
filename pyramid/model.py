"""The adapter boundary. All signals share one episode-local time axis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Episode:
    kind: str
    dataset: str
    key: str
    fps: float
    timestamps: np.ndarray
    task: str = ""
    signals: dict[str, np.ndarray] = field(default_factory=dict)
    videos: dict[str, Path] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
