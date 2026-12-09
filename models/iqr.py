"""IQR fences fit on one split and applied without looking ahead.

A sample is an alarm when it is strictly outside
``[Q1 - beta * IQR, Q3 + alpha * IQR]``. Quartiles for the global rule
come from rows where ``mask`` is true. The rolling rule's quartiles at
time t come from a trailing window that ends at t. Neither rule reads a
later sample.

Channel scopes are indices into the column axis. Nothing here names a
mission channel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from models.postprocess import apply_postprocess
from models.rolling import rolling_quartiles


SCOPES = ("per_channel", "sum", "per_or_sum", "column", "column_or_sum")


@dataclass(frozen=True)
class Quartiles:
    """Per-series Q1 and Q3. ``sum_q1`` is the quartile of the row sum."""

    q1: np.ndarray
    q3: np.ndarray
    sum_q1: float
    sum_q3: float


@dataclass(frozen=True)
class IQRSpec:
    scope: str
    alpha: float
    beta: float
    column: int | None = None
    window: int | None = None
    post_k: int = 1
    post_extend: int = 0

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"unknown scope {self.scope!r}")
        if self.scope in ("column", "column_or_sum") and self.column is None:
            raise ValueError(f"scope {self.scope} needs a column index")
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be non-negative")


def fit_quartiles(values: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> Quartiles:
    """Quartiles of rows selected by ``mask``.

    A channel uses its own nominal rows (``labels == 0``). The sum uses
    rows where every channel is nominal, so an annotated spike on one
    channel does not set the fence for the subsystem total. Rows outside
    ``mask`` are not read.
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    mask = np.asarray(mask, dtype=bool)
    if values.ndim != 2:
        raise ValueError(f"values ndim is {values.ndim}, expected 2")
    if len(mask) != len(values):
        raise ValueError("mask length does not match values")
    selected = values[mask]
    selected_labels = labels[mask]
    if len(selected) == 0:
        raise ValueError("mask selected no rows")
    n_channels = selected.shape[1]
    q1 = np.empty(n_channels, dtype=np.float64)
    q3 = np.empty(n_channels, dtype=np.float64)
    for index in range(n_channels):
        column = selected[:, index]
        nominal = column[selected_labels[:, index] == 0]
        if len(nominal) == 0:
            raise ValueError(f"channel {index} has no nominal rows inside the mask")
        q1[index], q3[index] = np.quantile(nominal, [0.25, 0.75])
    all_nominal = np.all(selected_labels == 0, axis=1)
    if not np.any(all_nominal):
        raise ValueError("no row is nominal on every channel")
    sum_q1, sum_q3 = np.quantile(selected[all_nominal].sum(axis=1), [0.25, 0.75])
    return Quartiles(q1=q1, q3=q3, sum_q1=float(sum_q1), sum_q3=float(sum_q3))


def fences(q1: np.ndarray, q3: np.ndarray, alpha: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    iqr = np.asarray(q3, dtype=np.float64) - np.asarray(q1, dtype=np.float64)
    lower = np.asarray(q1, dtype=np.float64) - beta * iqr
    upper = np.asarray(q3, dtype=np.float64) + alpha * iqr
    return lower, upper


def _outside(values: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return ((values < lower) | (values > upper)).astype(np.uint8)


def mask_from_fences(
    values: np.ndarray,
    per_q1: np.ndarray,
    per_q3: np.ndarray,
    sum_q1: np.ndarray,
    sum_q3: np.ndarray,
    spec: IQRSpec,
) -> np.ndarray:
    """Threshold precomputed quartiles. Rolling quartiles are arrays over time."""
    values = np.asarray(values, dtype=np.float64)
    per_lower, per_upper = fences(per_q1, per_q3, spec.alpha, spec.beta)
    per = _outside(values, per_lower, per_upper)
    total = values.sum(axis=1, keepdims=True)
    sum_lower, sum_upper = fences(sum_q1, sum_q3, spec.alpha, spec.beta)
    if np.ndim(sum_lower) == 0:
        summed = _outside(total, sum_lower, sum_upper)
    else:
        summed = _outside(total, np.asarray(sum_lower)[:, None], np.asarray(sum_upper)[:, None])
    alarms = _combine(per, np.repeat(summed, values.shape[1], axis=1), spec)
    return apply_postprocess(alarms, spec.post_k, spec.post_extend)


def alarms_from_quartiles(values: np.ndarray, fitted: Quartiles, spec: IQRSpec) -> np.ndarray:
    """Global fences. ``fitted`` must have been built on the allowed split."""
    return mask_from_fences(values, fitted.q1, fitted.q3, fitted.sum_q1, fitted.sum_q3, spec)


def alarms_from_rolling(values: np.ndarray, spec: IQRSpec) -> np.ndarray:
    """Trailing fences. ``spec.window`` includes the current sample."""
    if spec.window is None:
        raise ValueError("rolling IQR needs a window")
    values = np.asarray(values, dtype=np.float64)
    per_q1, per_q3 = rolling_quartiles(values, spec.window)
    sum_q1, sum_q3 = rolling_quartiles(values.sum(axis=1), spec.window)
    return mask_from_fences(values, per_q1, per_q3, sum_q1, sum_q3, spec)


def _combine(per: np.ndarray, broadcast: np.ndarray, spec: IQRSpec) -> np.ndarray:
    n_rows, n_channels = per.shape
    if spec.scope == "per_channel":
        return per
    if spec.scope == "sum":
        return broadcast
    if spec.scope == "per_or_sum":
        return np.maximum(per, broadcast)
    if spec.column is None or not 0 <= spec.column < n_channels:
        raise ValueError(f"column {spec.column} is outside 0..{n_channels - 1}")
    single = np.zeros((n_rows, n_channels), dtype=np.uint8)
    single[:, spec.column] = per[:, spec.column]
    if spec.scope == "column":
        return single
    if spec.scope == "column_or_sum":
        return np.maximum(single, broadcast)
    raise ValueError(f"unknown scope {spec.scope!r}")
