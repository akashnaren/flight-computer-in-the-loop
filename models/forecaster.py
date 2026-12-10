"""Small causal TCN forecaster.

The network maps a past window to the next sample of the target
channels. Convolutions are left-padded, so a time step inside the
window does not read a later step. Training and inference are separate
functions: ``train_forecaster`` fits weights, ``absolute_errors`` only
runs the network.

Annotated rows are kept in the training windows. Normalization uses
nominal rows only, from the fit mask, so a labeled spike does not set
the scale. The fit mask is the caller's training split; this module
does not look at the test split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.lib.stride_tricks import as_strided
from torch import nn


@dataclass(frozen=True)
class NormStats:
    mean: np.ndarray
    std: np.ndarray


@dataclass(frozen=True)
class TrainHistory:
    epochs: int
    best_val_mse: float
    steps_per_epoch: int


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class CausalForecaster(nn.Module):
    """1D temporal convolutional network. Input is ``(batch, time, features)``."""

    def __init__(
        self,
        n_in: int,
        n_out: int,
        hidden: int = 16,
        kernel: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__()
        layers: list[CausalConv1d] = []
        in_channels = n_in
        for dilation in dilations:
            layers.append(CausalConv1d(in_channels, hidden, kernel, dilation))
            in_channels = hidden
        self.layers = nn.ModuleList(layers)
        self.head = nn.Linear(hidden, n_out)
        self.n_in = n_in
        self.n_out = n_out

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x.transpose(1, 2)
        for layer in self.layers:
            hidden = torch.relu(layer(hidden))
        return hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.encode(x)
        return self.head(hidden[:, :, -1])

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Per-time output. Position t depends only on inputs at or before t."""
        hidden = self.encode(x)
        return self.head(hidden.transpose(1, 2))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def fit_norm(values: np.ndarray, labels: np.ndarray) -> NormStats:
    """Mean and standard deviation on rows whose every label is nominal.

    A zero standard deviation becomes 1, matching the Global STD
    replacement, so a constant column stays finite after scaling.
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    nominal = np.all(labels == 0, axis=1)
    if not np.any(nominal):
        raise ValueError("no nominal rows for normalization")
    used = values[nominal]
    mean = used.mean(axis=0)
    std = used.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    return NormStats(mean=mean, std=std)


def receptive_field(kernel: int, dilations: tuple[int, ...]) -> int:
    """How many past samples, including the current one, the stack can see."""
    return 1 + (kernel - 1) * sum(dilations)


def _windows(values: np.ndarray, times: np.ndarray, window: int) -> np.ndarray:
    """Windows ``values[t - window:t]`` for each t in ``times``.

    A contiguous series is read through a stride view. The copy is only
    the gathered batch, and index ``t`` does not include sample ``t``.
    """
    values = np.ascontiguousarray(values)
    stride_row, stride_col = values.strides
    view = as_strided(
        values,
        shape=(len(values) - window + 1, window, values.shape[1]),
        strides=(stride_row, stride_row, stride_col),
    )
    return view[np.asarray(times) - window]


def train_forecaster(
    values: np.ndarray,
    labels: np.ndarray,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
    n_targets: int,
    seed: int,
    window: int,
    hidden: int = 16,
    kernel: int = 5,
    dilations: tuple[int, ...] = (1, 2, 4),
    batch_size: int = 512,
    max_epochs: int = 3,
    patience: int = 2,
    lr: float = 1e-3,
    val_points: int = 20000,
    max_steps_per_epoch: int | None = None,
) -> tuple[CausalForecaster, NormStats, TrainHistory]:
    """Fit on ``fit_mask`` rows, including annotated anomalies.

    Early stopping watches mean squared error on ``val_mask``. That loss
    does not use the event labels. ``val_points`` caps how many
    validation positions are averaged per epoch. The subset is a seeded
    random sample, not a score-based subset.
    """
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    val_mask = np.asarray(val_mask, dtype=bool)
    if values.shape[1] < n_targets:
        raise ValueError("values have fewer columns than n_targets")
    norm = fit_norm(values[fit_mask], labels[fit_mask])
    scaled = (values - norm.mean) / norm.std

    positions = np.flatnonzero(fit_mask)
    positions = positions[positions >= window]
    if len(positions) == 0:
        raise ValueError("fit mask has no row with a full past window")
    val_positions = np.flatnonzero(val_mask)
    val_positions = val_positions[val_positions >= window]
    if len(val_positions) == 0:
        raise ValueError("validation mask has no row with a full past window")
    rng = np.random.default_rng(seed)
    if len(val_positions) > val_points:
        val_positions = np.sort(rng.choice(val_positions, size=val_points, replace=False))

    torch.manual_seed(seed)
    model = CausalForecaster(values.shape[1], n_targets, hidden, kernel, dilations)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    best_mse = float("inf")
    waited = 0
    epochs_run = 0
    steps = 0

    val_x = torch.from_numpy(np.ascontiguousarray(_windows(scaled, val_positions, window), dtype=np.float32))
    val_y = torch.from_numpy(np.ascontiguousarray(scaled[val_positions, :n_targets], dtype=np.float32))

    for epoch in range(max_epochs):
        order = rng.permutation(positions)
        if max_steps_per_epoch is not None:
            order = order[: max_steps_per_epoch * batch_size]
        model.train()
        steps = 0
        for start in range(0, len(order) - batch_size + 1, batch_size):
            times = order[start : start + batch_size]
            batch_x = torch.from_numpy(np.ascontiguousarray(_windows(scaled, times, window), dtype=np.float32))
            batch_y = torch.from_numpy(np.ascontiguousarray(scaled[times, :n_targets], dtype=np.float32))
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(batch_x), batch_y).backward()
            optimizer.step()
            steps += 1
        model.eval()
        with torch.no_grad():
            mse = float(loss_fn(model(val_x), val_y).item())
        epochs_run = epoch + 1
        print(f"forecaster seed {seed} epoch {epochs_run} steps {steps} val_mse {mse:.6g}", flush=True)
        if mse < best_mse - 1e-8:
            best_mse = mse
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, norm, TrainHistory(epochs=epochs_run, best_val_mse=best_mse, steps_per_epoch=steps)


@torch.no_grad()
def absolute_errors(
    model: CausalForecaster,
    values: np.ndarray,
    norm: NormStats,
    window: int,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Absolute error of the one-step forecast, in the original units.

    The forecast at t uses ``values[t - window : t]`` and is compared
    with ``values[t]``. Rows before ``window`` have no forecast; their
    error is 0 and the valid mask is false. Targets are the first
    ``model.n_out`` columns. Extra columns are inputs only.
    """
    values = np.asarray(values, dtype=np.float64)
    n_rows = len(values)
    errors = np.zeros((n_rows, model.n_out), dtype=np.float64)
    valid = np.zeros(n_rows, dtype=bool)
    if n_rows <= window:
        return errors, valid
    scaled = (values - norm.mean) / norm.std
    times = np.arange(window, n_rows, dtype=np.int64)
    valid[window:] = True
    model.eval()
    for start in range(0, len(times), batch_size):
        batch_times = times[start : start + batch_size]
        batch_x = torch.from_numpy(
            np.ascontiguousarray(_windows(scaled, batch_times, window), dtype=np.float32)
        )
        predicted = model(batch_x).numpy()
        predicted_raw = predicted * norm.std[: model.n_out] + norm.mean[: model.n_out]
        errors[batch_times] = np.abs(values[batch_times, : model.n_out] - predicted_raw)
    return errors, valid
