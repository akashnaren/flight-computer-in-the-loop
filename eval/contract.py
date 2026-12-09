"""Detector output contract used by the ESA-ADB runner.

``std_alg.py`` writes one row per timestamp and one column per target channel
with ``np.savetxt`` and no header. ``Experiment.scale_scores`` then min-max
scales each column and the runner casts the result to uint8. A column that is
already 0/1 survives that cast. A continuous column collapses.
"""

from pathlib import Path

import numpy as np


def check_scores(scores: np.ndarray, n_timestamps: int, n_channels: int) -> None:
    if scores.ndim != 2:
        raise ValueError(f"scores ndim is {scores.ndim}, expected 2")
    if scores.shape != (n_timestamps, n_channels):
        raise ValueError(f"scores shape is {scores.shape}, expected {(n_timestamps, n_channels)}")
    if scores.dtype != np.uint8:
        raise ValueError(f"scores dtype is {scores.dtype}, expected uint8")
    present = set(np.unique(scores).tolist())
    if not present <= {0, 1}:
        raise ValueError(f"scores contain {sorted(present)}, expected only 0 and 1")


def write_scores(path: Path, scores: np.ndarray) -> None:
    check_scores(scores, scores.shape[0], scores.shape[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, scores, fmt="%d", delimiter=",")


def read_scores(path: Path) -> np.ndarray:
    loaded = np.loadtxt(path, delimiter=",", dtype=np.uint8)
    if loaded.ndim == 1:
        loaded = loaded.reshape(-1, 1)
    return loaded
