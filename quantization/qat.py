"""Quantization-aware fine-tuning with the stage 2 optimizer recipe.

Fake-quant uses the frozen PTQ scales. Straight-through estimation
passes the gradient through the round. The training budget matches
stage 2: Adam 1e-3, batch 512, 2048 steps per epoch, cap 40, patience 4.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from models.forecaster import CausalForecaster, TrainHistory, _windows
from quantization.fakequant import FakeQuantForecaster
from quantization.graph import QuantGraph


def train_qat(
    model: CausalForecaster,
    graph: QuantGraph,
    values: np.ndarray,
    labels: np.ndarray,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
    n_targets: int,
    seed: int,
    window: int,
    batch_size: int = 512,
    max_epochs: int = 40,
    patience: int = 4,
    lr: float = 1e-3,
    val_points: int = 20000,
    max_steps_per_epoch: int | None = 2048,
) -> tuple[CausalForecaster, TrainHistory]:
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    val_mask = np.asarray(val_mask, dtype=bool)
    scaled = (values - graph.norm_mean) / graph.norm_std
    positions = np.flatnonzero(fit_mask)
    positions = positions[positions >= window]
    val_positions = np.flatnonzero(val_mask)
    val_positions = val_positions[val_positions >= window]
    rng = np.random.default_rng(seed)
    if len(val_positions) > val_points:
        val_positions = np.sort(rng.choice(val_positions, size=val_points, replace=False))
    torch.manual_seed(seed)
    wrapped = FakeQuantForecaster(model, graph, live_weights=True)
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
            loss_fn(wrapped(batch_x), batch_y).backward()
            optimizer.step()
            steps += 1
        model.eval()
        with torch.no_grad():
            mse = float(loss_fn(wrapped(val_x), val_y).item())
        epochs_run = epoch + 1
        print(f"qat seed {seed} epoch {epochs_run} steps {steps} val_mse {mse:.6g}", flush=True)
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
    return model, TrainHistory(epochs=epochs_run, best_val_mse=best_mse, steps_per_epoch=steps)
