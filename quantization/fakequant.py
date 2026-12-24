"""Fake-quantized PyTorch forward that mirrors the integer graph.

Weights and activations are rounded to the same grids as the integer
path, then the arithmetic is float. Alarm parity is checked against
``integer_absolute_errors``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from models.forecaster import CausalForecaster, _windows
from quantization.graph import QuantGraph, QuantLayer


def _fake(values: torch.Tensor, scale: float, qmax: int) -> torch.Tensor:
    quantized = torch.clamp(torch.round(values / scale), -qmax, qmax)
    dequantized = quantized * scale
    # Straight-through estimator: the forward value is quantized, the
    # backward pass treats the round as identity.
    return values + (dequantized - values).detach()


def _dequant_conv_weight(layer: QuantLayer) -> torch.Tensor:
    codes = layer.weights.astype(np.float64)
    scales = layer.weight_scales.reshape(-1, 1, 1)
    return torch.from_numpy((codes * scales).astype(np.float32))


def _dequant_linear_weight(layer: QuantLayer) -> torch.Tensor:
    codes = layer.weights.astype(np.float64)
    scales = layer.weight_scales.reshape(-1, 1)
    return torch.from_numpy((codes * scales).astype(np.float32))


def _dequant_bias(layer: QuantLayer) -> torch.Tensor:
    restored = layer.bias.astype(np.float64) * layer.input_scale.scale * layer.weight_scales
    return torch.from_numpy(restored.astype(np.float32))


def _fake_per_channel_weight(weight: torch.Tensor, scales: np.ndarray, qmax: int) -> torch.Tensor:
    scale = torch.from_numpy(np.asarray(scales, dtype=np.float32)).to(weight.device)
    view = scale.reshape(-1, *([1] * (weight.ndim - 1)))
    return _fake(weight, view, qmax)


class FakeQuantForecaster(nn.Module):
    def __init__(self, model: CausalForecaster, graph: QuantGraph, live_weights: bool = False) -> None:
        super().__init__()
        self.model = model
        self.graph = graph
        self.live_weights = live_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        graph = self.graph
        hidden = _fake(x, graph.input_scale.scale, graph.input_scale.qmax).transpose(1, 2)
        for conv, layer in zip(self.model.layers, graph.layers):
            if self.live_weights:
                weight = _fake_per_channel_weight(conv.conv.weight, layer.weight_scales, graph.weight_qmax)
                bias = conv.conv.bias
            else:
                weight = _dequant_conv_weight(layer)
                bias = _dequant_bias(layer)
            padded = nn.functional.pad(hidden, (conv.pad, 0))
            raw = nn.functional.conv1d(padded, weight, bias, dilation=conv.conv.dilation)
            activated = torch.relu(raw) if layer.relu else raw
            hidden = _fake(activated, layer.output_scale.scale, layer.output_scale.qmax)
        last = hidden[:, :, -1]
        if self.live_weights:
            head_w = _fake_per_channel_weight(self.model.head.weight, graph.head.weight_scales, graph.weight_qmax)
            head_b = self.model.head.bias
        else:
            head_w = _dequant_linear_weight(graph.head)
            head_b = _dequant_bias(graph.head)
        raw_head = nn.functional.linear(last, head_w, head_b)
        return _fake(raw_head, graph.head.output_scale.scale, graph.head.output_scale.qmax)


@torch.no_grad()
def fakequant_absolute_errors(
    model: CausalForecaster,
    graph: QuantGraph,
    values: np.ndarray,
    window: int,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    n_rows = len(values)
    errors = np.zeros((n_rows, graph.n_out), dtype=np.float64)
    valid = np.zeros(n_rows, dtype=bool)
    if n_rows <= window:
        return errors, valid
    scaled = (values - graph.norm_mean) / graph.norm_std
    times = np.arange(window, n_rows, dtype=np.int64)
    valid[window:] = True
    wrapped = FakeQuantForecaster(model, graph)
    wrapped.eval()
    for start in range(0, len(times), batch_size):
        batch_times = times[start : start + batch_size]
        batch_x = torch.from_numpy(np.ascontiguousarray(_windows(scaled, batch_times, window), dtype=np.float32))
        predicted_norm = wrapped(batch_x).numpy().astype(np.float64)
        predicted_raw = predicted_norm * graph.norm_std[: graph.n_out] + graph.norm_mean[: graph.n_out]
        errors[batch_times] = np.abs(values[batch_times, : graph.n_out] - predicted_raw)
    return errors, valid
