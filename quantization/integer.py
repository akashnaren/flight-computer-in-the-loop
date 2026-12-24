"""Integer-only TCN forward pass.

The hot path uses int8 kernels and int32 accumulators. Requantization is
the integer multiply-and-shift in ``quantization.params``. There is no
floating-point multiply in the convolution, ReLU, or linear head.
Dequantization of the six outputs happens after the integer graph, when
the forecast is compared with the original-unit sample.
"""

from __future__ import annotations

import numpy as np

from quantization.graph import QuantGraph, QuantLayer
from quantization.params import clamp_to_qmax, multiply_by_quantized_multiplier, quantize_symmetric


def _pad_left(sequence: np.ndarray, pad: int) -> np.ndarray:
    if pad <= 0:
        return sequence
    zeros = np.zeros((pad, sequence.shape[1]), dtype=sequence.dtype)
    return np.concatenate([zeros, sequence], axis=0)


def conv1d_int(sequence: np.ndarray, layer: QuantLayer) -> np.ndarray:
    """Causal dilated conv. ``sequence`` is ``(time, in)`` int8.

    Returns int32 accumulators of shape ``(time, out)``.
    """
    weights = np.asarray(layer.weights, dtype=np.int8)
    out_channels, in_channels, kernel = weights.shape
    if sequence.shape[1] != in_channels:
        raise ValueError(f"input channels {sequence.shape[1]} != weight in {in_channels}")
    pad = (kernel - 1) * layer.dilation
    padded = _pad_left(np.asarray(sequence, dtype=np.int8), pad)
    time = sequence.shape[0]
    acc = np.zeros((time, out_channels), dtype=np.int32)
    for tap in range(kernel):
        offset = tap * layer.dilation
        slice_in = padded[offset : offset + time].astype(np.int32)
        kernel_w = weights[:, :, tap].astype(np.int32)
        acc += slice_in @ kernel_w.T
    acc += layer.bias.astype(np.int32)
    return acc


def requantize_acc(acc: np.ndarray, layer: QuantLayer) -> np.ndarray:
    out = np.empty(acc.shape, dtype=np.int32)
    for channel in range(acc.shape[1]):
        out[:, channel] = multiply_by_quantized_multiplier(
            acc[:, channel], int(layer.multipliers[channel]), int(layer.shifts[channel])
        )
    quantized = clamp_to_qmax(out, layer.output_scale.qmax)
    if layer.relu:
        quantized = np.maximum(quantized, 0).astype(np.int8)
    return quantized


def linear_int(hidden: np.ndarray, layer: QuantLayer) -> np.ndarray:
    """``hidden`` is ``(time, in)`` int8. Head weights are ``(out, in)``."""
    weights = np.asarray(layer.weights, dtype=np.int8)
    acc = hidden.astype(np.int32) @ weights.astype(np.int32).T
    acc += layer.bias.astype(np.int32)
    return requantize_acc(acc, layer)


def integer_forward_sequence(graph: QuantGraph, scaled_series: np.ndarray) -> np.ndarray:
    """Integer graph on a scaled series. Returns int8 head codes ``(time, n_out)``."""
    quantized = quantize_symmetric(scaled_series, graph.input_scale)
    hidden = quantized
    for layer in graph.layers:
        acc = conv1d_int(hidden, layer)
        hidden = requantize_acc(acc, layer)
    return linear_int(hidden, graph.head)


def integer_window_forecast(graph: QuantGraph, scaled_window: np.ndarray) -> np.ndarray:
    """One window ``(window, n_in)`` to int8 head codes of length ``n_out``."""
    return integer_forward_sequence(graph, scaled_window)[-1]


def dequant_forecast(graph: QuantGraph, quantized_head: np.ndarray) -> np.ndarray:
    """Map int8 head codes back to original units."""
    normalized = np.asarray(quantized_head, dtype=np.float64) * graph.head.output_scale.scale
    return normalized * graph.norm_std[: graph.n_out] + graph.norm_mean[: graph.n_out]


def integer_absolute_errors(
    graph: QuantGraph,
    values: np.ndarray,
    window: int,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Absolute one-step error from the integer windowed forward.

    Each forecast at t uses ``values[t - window:t]``, matching the float
    ``absolute_errors`` contract. Rows before ``window`` stay invalid.
    """
    values = np.asarray(values, dtype=np.float64)
    n_rows = len(values)
    errors = np.zeros((n_rows, graph.n_out), dtype=np.float64)
    valid = np.zeros(n_rows, dtype=bool)
    if n_rows <= window:
        return errors, valid
    scaled = (values - graph.norm_mean) / graph.norm_std
    times = np.arange(window, n_rows, dtype=np.int64)
    valid[window:] = True
    for start in range(0, len(times), batch_size):
        batch_times = times[start : start + batch_size]
        forecasts = np.empty((len(batch_times), graph.n_out), dtype=np.int8)
        for index, time in enumerate(batch_times):
            window_scaled = scaled[time - window : time]
            forecasts[index] = integer_window_forecast(graph, window_scaled)
        predicted_raw = dequant_forecast(graph, forecasts)
        errors[batch_times] = np.abs(values[batch_times, : graph.n_out] - predicted_raw)
    return errors, valid


def integer_absolute_errors_sequence(
    graph: QuantGraph,
    values: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Same errors as ``integer_absolute_errors`` when receptive field equals ``window``.

    The causal stack's output at index ``t - 1`` then depends only on
    ``values[t - window:t]``. This path is the one used on the full test
    series, because a window loop over millions of rows is unnecessary
    once the receptive field matches the training window.
    """
    values = np.asarray(values, dtype=np.float64)
    n_rows = len(values)
    errors = np.zeros((n_rows, graph.n_out), dtype=np.float64)
    valid = np.zeros(n_rows, dtype=bool)
    if n_rows <= window:
        return errors, valid
    scaled = (values - graph.norm_mean) / graph.norm_std
    quantized_head = integer_forward_sequence(graph, scaled)
    predicted = dequant_forecast(graph, quantized_head[:-1])
    errors[1:] = np.abs(values[1:, : graph.n_out] - predicted)
    valid[window:] = True
    errors[:window] = 0.0
    return errors, valid
