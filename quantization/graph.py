"""Quantized TCN graph: integer tensors plus the scales that produced them.

Weights are per-output-channel symmetric. Activations and the network
input are per-tensor symmetric. Biases are int32 at scale
``input_scale * weight_scale[channel]``. Zero-points are 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quantization.params import QuantScale, quantize_multiplier, quantize_symmetric, symmetric_scale


@dataclass
class QuantLayer:
    weights: np.ndarray
    bias: np.ndarray
    weight_scales: np.ndarray
    input_scale: QuantScale
    output_scale: QuantScale
    dilation: int
    kernel: int
    multipliers: np.ndarray
    shifts: np.ndarray
    relu: bool
    kind: str


@dataclass
class QuantGraph:
    n_in: int
    n_out: int
    hidden: int
    kernel: int
    dilations: tuple[int, ...]
    window: int
    input_scale: QuantScale
    layers: list[QuantLayer]
    head: QuantLayer
    norm_mean: np.ndarray
    norm_std: np.ndarray
    act_qmax: int
    weight_qmax: int
    calibration_rows: int
    extras: dict = field(default_factory=dict)


def _multipliers(input_scale: float, weight_scales: np.ndarray, output_scale: float) -> tuple[np.ndarray, np.ndarray]:
    multipliers = np.empty(len(weight_scales), dtype=np.int32)
    shifts = np.empty(len(weight_scales), dtype=np.int32)
    for index, weight_scale in enumerate(weight_scales):
        real = float(input_scale) * float(weight_scale) / float(output_scale)
        quantized, shift = quantize_multiplier(real)
        multipliers[index] = quantized
        shifts[index] = shift
    return multipliers, shifts


def quantize_weight_per_channel(weight: np.ndarray, qmax: int) -> tuple[np.ndarray, np.ndarray]:
    """``weight`` is ``(out, in, kernel)`` or ``(out, in)`` for the linear head."""
    array = np.asarray(weight, dtype=np.float64)
    out_channels = array.shape[0]
    scales = np.empty(out_channels, dtype=np.float64)
    quantized = np.empty(array.shape, dtype=np.int8)
    for channel in range(out_channels):
        peak = float(np.max(np.abs(array[channel])))
        spec = symmetric_scale(peak, qmax)
        scales[channel] = spec.scale
        quantized[channel] = quantize_symmetric(array[channel], spec)
    return quantized, scales


def quantize_bias(bias: np.ndarray, input_scale: float, weight_scales: np.ndarray) -> np.ndarray:
    bias = np.asarray(bias, dtype=np.float64)
    scales = float(input_scale) * np.asarray(weight_scales, dtype=np.float64)
    quantized = np.rint(bias / scales)
    info = np.iinfo(np.int32)
    clipped = np.clip(quantized, info.min, info.max)
    return clipped.astype(np.int32)


def make_layer(
    weight: np.ndarray,
    bias: np.ndarray,
    input_scale: QuantScale,
    output_scale: QuantScale,
    weight_qmax: int,
    dilation: int,
    kernel: int,
    relu: bool,
    kind: str,
) -> QuantLayer:
    quantized, weight_scales = quantize_weight_per_channel(weight, weight_qmax)
    quantized_bias = quantize_bias(bias, input_scale.scale, weight_scales)
    multipliers, shifts = _multipliers(input_scale.scale, weight_scales, output_scale.scale)
    return QuantLayer(
        weights=quantized,
        bias=quantized_bias,
        weight_scales=weight_scales,
        input_scale=input_scale,
        output_scale=output_scale,
        dilation=dilation,
        kernel=kernel,
        multipliers=multipliers,
        shifts=shifts,
        relu=relu,
        kind=kind,
    )
