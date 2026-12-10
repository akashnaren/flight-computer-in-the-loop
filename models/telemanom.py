"""Causal inference for the published Telemanom-ESA LSTM.

The network matches ESA-ADB ``telemanom/modeling.py`` at commit
``c0b6b7273e3700c22a2fc02187bf2ae293e7027d``: two LSTM layers of 80
units and a linear map to 6 channels times 10 future steps. Dropout in
that file is 0.3 and is inactive at inference, so this module has no
dropout parameters.

The error at time t compares the first predicted step with the sample
at t. The input is ``values[t - window:t]``. The sample at t is the
target, not an input. Keras stores one LSTM bias. PyTorch stores two.
The Keras bias is copied onto the input bias and the recurrent bias is
left at zero, which matches Keras on a random batch to about 1e-6.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn


WINDOW = 250
HIDDEN = 80
HORIZON = 10
CHANNELS = 6


class TelemanomESA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(CHANNELS, HIDDEN, batch_first=True)
        self.lstm2 = nn.LSTM(HIDDEN, HIDDEN, batch_first=True)
        self.dense = nn.Linear(HIDDEN, CHANNELS * HORIZON)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        sequence, _state = self.lstm1(windows)
        sequence, _state = self.lstm2(sequence)
        return self.dense(sequence[:, -1]).reshape(-1, HORIZON, CHANNELS)


def keras_parameter_count(model: TelemanomESA) -> int:
    """Parameters stored in the Keras file.

    PyTorch keeps a second LSTM bias that this loader leaves at zero.
    That half is not in the published file, so it is not counted here.
    """
    count = model.dense.weight.numel() + model.dense.bias.numel()
    for layer in (model.lstm1, model.lstm2):
        count += layer.weight_ih_l0.numel()
        count += layer.weight_hh_l0.numel()
        count += layer.bias_ih_l0.numel()
    return int(count)


def _copy_lstm(layer: nn.LSTM, group: h5py.Group) -> None:
    kernel = np.array(group["kernel:0"], dtype=np.float32)
    recurrent = np.array(group["recurrent_kernel:0"], dtype=np.float32)
    bias = np.array(group["bias:0"], dtype=np.float32)
    with torch.no_grad():
        layer.weight_ih_l0.copy_(torch.from_numpy(np.ascontiguousarray(kernel.T)))
        layer.weight_hh_l0.copy_(torch.from_numpy(np.ascontiguousarray(recurrent.T)))
        layer.bias_ih_l0.copy_(torch.from_numpy(np.ascontiguousarray(bias)))
        layer.bias_hh_l0.zero_()


def load_keras_weights(model: TelemanomESA, path: Path) -> None:
    """Load the published ``model.h5`` (Keras gate order input, forget, cell, output)."""
    with h5py.File(path, "r") as handle:
        weights = handle["model_weights"]
        _copy_lstm(model.lstm1, weights["lstm/lstm/lstm_cell"])
        _copy_lstm(model.lstm2, weights["lstm_1/lstm_1/lstm_cell_1"])
        kernel = np.array(weights["dense/dense/kernel:0"], dtype=np.float32)
        bias = np.array(weights["dense/dense/bias:0"], dtype=np.float32)
    with torch.no_grad():
        model.dense.weight.copy_(torch.from_numpy(np.ascontiguousarray(kernel.T)))
        model.dense.bias.copy_(torch.from_numpy(np.ascontiguousarray(bias)))
    model.eval()


def prediction_errors(
    model: TelemanomESA,
    values: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    window: int = WINDOW,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Absolute one-step error in the original units.

    ``means`` and ``stds`` are the scale shipped with the weights. A zero
    standard deviation would divide by one, which does not happen for the
    published scale. Rows before ``window`` are invalid and stay zero.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != CHANNELS:
        raise ValueError(f"expected shape (time, {CHANNELS}), got {values.shape}")
    if window < 1:
        raise ValueError("window must be at least 1")
    means = np.asarray(means, dtype=np.float64).reshape(CHANNELS)
    stds = np.asarray(stds, dtype=np.float64).reshape(CHANNELS)
    scale = np.where(stds == 0.0, 1.0, stds)
    normalized = ((values - means) / scale).astype(np.float32, copy=False)
    length = len(values)
    errors = np.zeros((length, CHANNELS), dtype=np.float64)
    valid = np.zeros(length, dtype=bool)
    if length <= window:
        return errors, valid
    model.eval()
    offsets = np.arange(window, dtype=np.int64)
    positions = np.arange(window, length, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(positions), batch_size):
            batch_positions = positions[start : start + batch_size]
            index = batch_positions[:, None] - window + offsets[None, :]
            batch = torch.from_numpy(np.ascontiguousarray(normalized[index]))
            predicted = model(batch)[:, 0, :].numpy()
            unscaled = predicted.astype(np.float64) * scale + means
            errors[batch_positions] = np.abs(unscaled - values[batch_positions])
            valid[batch_positions] = True
            done = start + len(batch_positions)
            report_every = batch_size * 200
            if len(positions) > report_every and (done == len(positions) or done % report_every == 0):
                print(f"telemanom steps {done}/{len(positions)}", flush=True)
    return errors, valid
