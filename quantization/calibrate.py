"""Collect activation peaks on nominal training rows only.

Calibration never reads the test split. A row is eligible when every
channel label is 0 and a full past window exists. The peak is the
maximum absolute value of that tensor on the eligible windows.
"""

from __future__ import annotations

import numpy as np
import torch

from models.forecaster import CausalForecaster, NormStats, _windows
from quantization.params import INT8_QMAX, QuantScale, symmetric_scale


def nominal_window_times(
    labels: np.ndarray,
    window: int,
    fit_mask: np.ndarray,
    limit: int,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(labels)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    eligible = fit_mask & np.all(labels == 0, axis=1)
    times = np.flatnonzero(eligible)
    times = times[times >= window]
    if len(times) == 0:
        raise ValueError("no nominal training rows with a full window")
    if len(times) > limit:
        rng = np.random.default_rng(seed)
        times = np.sort(rng.choice(times, size=limit, replace=False))
    return times.astype(np.int64)


@torch.no_grad()
def collect_peaks(
    model: CausalForecaster,
    values: np.ndarray,
    labels: np.ndarray,
    norm: NormStats,
    window: int,
    fit_mask: np.ndarray,
    limit: int = 20000,
    seed: int = 0,
    batch_size: int = 512,
) -> dict[str, float]:
    """Peak absolute activations of input, each ReLU output, and the head."""
    times = nominal_window_times(labels, window, fit_mask, limit, seed)
    scaled = (np.asarray(values, dtype=np.float64) - norm.mean) / norm.std
    peaks = {"input": 0.0, "head": 0.0}
    for index in range(len(model.layers)):
        peaks[f"layer{index}"] = 0.0
    model.eval()
    for start in range(0, len(times), batch_size):
        batch_times = times[start : start + batch_size]
        windows = _windows(scaled, batch_times, window)
        tensor = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
        peaks["input"] = max(peaks["input"], float(np.max(np.abs(windows))))
        hidden = tensor.transpose(1, 2)
        for index, layer in enumerate(model.layers):
            hidden = torch.relu(layer(hidden))
            peaks[f"layer{index}"] = max(peaks[f"layer{index}"], float(hidden.abs().max().item()))
        head = model.head(hidden[:, :, -1])
        peaks["head"] = max(peaks["head"], float(head.abs().max().item()))
    peaks["n_windows"] = float(len(times))
    return peaks


def scales_from_peaks(peaks: dict[str, float], n_layers: int, act_qmax: int = INT8_QMAX) -> dict[str, QuantScale]:
    scales = {"input": symmetric_scale(peaks["input"], act_qmax)}
    for index in range(n_layers):
        scales[f"layer{index}"] = symmetric_scale(peaks[f"layer{index}"], act_qmax)
    scales["head"] = symmetric_scale(peaks["head"], act_qmax)
    return scales
