"""Threshold a non-negative error series without using a later sample.

Static fences are quantiles of the rows where ``fit_mask`` is true.
Trailing fences use a past window of the error itself. The valid mask
forces a 0 where the forecaster had no window yet.
"""

from __future__ import annotations

import numpy as np

from models.iqr import fences
from models.postprocess import apply_postprocess
from models.rolling import rolling_quartiles


def static_quantile_alarms(
    errors: np.ndarray,
    valid: np.ndarray,
    fit_mask: np.ndarray,
    quantile: float,
    post_k: int = 1,
    post_extend: int = 0,
) -> np.ndarray:
    """Alarm when a channel error is strictly above its fit-split quantile."""
    errors = np.asarray(errors, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    fit_mask = np.asarray(fit_mask, dtype=bool) & valid
    if not np.any(fit_mask):
        raise ValueError("fit mask selected no valid error rows")
    thresholds = np.quantile(errors[fit_mask], quantile, axis=0)
    alarms = ((errors > thresholds) & valid[:, None]).astype(np.uint8)
    return apply_postprocess(alarms, post_k, post_extend)


def trailing_error_alarms(
    errors: np.ndarray,
    valid: np.ndarray,
    window: int,
    alpha: float,
    beta: float,
    post_k: int = 1,
    post_extend: int = 0,
) -> np.ndarray:
    """Verde-style fences on error, with a trailing window instead of a centered one."""
    errors = np.asarray(errors, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    q1, q3 = rolling_quartiles(errors, window)
    lower, upper = fences(q1, q3, alpha, beta)
    alarms = (((errors < lower) | (errors > upper)) & valid[:, None]).astype(np.uint8)
    return apply_postprocess(alarms, post_k, post_extend)
