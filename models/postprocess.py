"""Causal alarm cleanup tuned on validation, then frozen.

``require_k`` keeps an alarm only when this sample and the previous
``k - 1`` samples are all alarms. ``extend_forward`` copies an alarm
onto the next ``steps`` samples. Both look backward only. The order is
persistence first, then the forward hold.
"""

import numpy as np


def require_k(alarms: np.ndarray, k: int) -> np.ndarray:
    alarms = np.asarray(alarms, dtype=np.uint8)
    if k <= 1:
        return alarms.copy()
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    cumulative = np.cumsum(alarms, axis=0, dtype=np.int32)
    previous = np.zeros_like(cumulative)
    previous[k:] = cumulative[:-k]
    window_sum = cumulative - previous
    kept = np.zeros_like(alarms)
    kept[k - 1 :] = (window_sum[k - 1 :] == k).astype(np.uint8)
    return kept


def extend_forward(alarms: np.ndarray, steps: int) -> np.ndarray:
    alarms = np.asarray(alarms, dtype=np.uint8)
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if steps == 0:
        return alarms.copy()
    extended = alarms.copy()
    for lag in range(1, steps + 1):
        extended[lag:] = np.maximum(extended[lag:], alarms[:-lag])
    return extended


def apply_postprocess(alarms: np.ndarray, k: int, steps: int) -> np.ndarray:
    return extend_forward(require_k(alarms, k), steps)
