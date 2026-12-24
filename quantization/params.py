"""Symmetric scale and integer requantization parameters.

Symmetric quantization uses zero-point 0. A real value ``x`` maps to
``clip(round(x / scale), -qmax, qmax)``. The scale is ``max(|x|) / qmax``
on the calibration set, or 1 when that maximum is 0.

Integer inference never divides by a float scale. The real multiplier
``input_scale * weight_scale / output_scale`` is stored as a Q31
significand and a right shift, matching the gemmlowp / TFLite
``QuantizeMultiplier`` decomposition used by integer-only kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


INT8_QMAX = 127
INT4_QMAX = 7


@dataclass(frozen=True)
class QuantScale:
    scale: float
    qmax: int
    zero_point: int = 0

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if self.qmax < 1:
            raise ValueError(f"qmax must be at least 1, got {self.qmax}")
        if self.zero_point != 0:
            raise ValueError("symmetric quantization uses zero-point 0")


def symmetric_scale(max_abs: float, qmax: int) -> QuantScale:
    """``max_abs / qmax``, with a unit scale when the tensor is identically 0."""
    peak = float(max_abs)
    if not math.isfinite(peak) or peak < 0:
        raise ValueError(f"max_abs must be a finite non-negative number, got {max_abs}")
    scale = 1.0 if peak == 0.0 else peak / float(qmax)
    return QuantScale(scale=scale, qmax=qmax, zero_point=0)


def quantize_symmetric(values: np.ndarray, spec: QuantScale) -> np.ndarray:
    """Round-to-nearest with ``np.rint`` (ties to even), then clip."""
    scaled = np.asarray(values, dtype=np.float64) / spec.scale
    rounded = np.rint(scaled)
    clipped = np.clip(rounded, -spec.qmax, spec.qmax)
    if spec.qmax <= INT4_QMAX:
        return clipped.astype(np.int8)
    return clipped.astype(np.int8)


def dequantize_symmetric(quantized: np.ndarray, spec: QuantScale) -> np.ndarray:
    return np.asarray(quantized, dtype=np.float64) * spec.scale


def quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    """Return ``(quantized_multiplier, shift)`` for integer requantization.

    ``shift`` is the TFLite signed shift: a positive value is a left shift
    before the doubling high multiply, a negative value is a right shift
    after it. The significand sits in ``[0.5, 1)`` and is stored as Q31.
    """
    if real_multiplier == 0.0:
        return 0, 0
    if not math.isfinite(real_multiplier) or real_multiplier < 0:
        raise ValueError(f"real multiplier must be finite and non-negative, got {real_multiplier}")
    significand, shift = math.frexp(real_multiplier)
    quantized = int(round(significand * (1 << 31)))
    if quantized == (1 << 31):
        quantized //= 2
        shift += 1
    if quantized > np.iinfo(np.int32).max:
        raise ValueError("quantized multiplier does not fit in int32")
    return int(quantized), int(shift)


def saturating_rounding_doubling_high_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """High 32 bits of ``left * right``, rounded, with int32 saturation."""
    left64 = np.asarray(left, dtype=np.int64)
    right64 = np.asarray(right, dtype=np.int64)
    overflow = (left64 == np.iinfo(np.int32).min) & (right64 == np.iinfo(np.int32).min)
    product = left64 * right64
    nudge = np.where(product >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    # Signed division toward zero, matching the C++ gemmlowp kernel.
    adjusted = product + nudge
    doubled = np.where(adjusted >= 0, adjusted // (1 << 31), -((-adjusted) // (1 << 31)))
    saturated = np.where(overflow, np.int64(np.iinfo(np.int32).max), doubled)
    return saturated.astype(np.int32)


def rounding_divide_by_pot(values: np.ndarray, exponent: int) -> np.ndarray:
    """Right shift by ``exponent`` with round-to-nearest, ties away from zero."""
    if exponent < 0:
        raise ValueError(f"exponent must be non-negative, got {exponent}")
    if exponent == 0:
        return np.asarray(values, dtype=np.int32)
    array = np.asarray(values, dtype=np.int32)
    mask = (1 << exponent) - 1
    remainder = np.bitwise_and(array, mask)
    threshold = (mask >> 1) + (array < 0).astype(np.int32)
    floor_shifted = array >> exponent
    return (floor_shifted + (remainder > threshold).astype(np.int32)).astype(np.int32)


def multiply_by_quantized_multiplier(
    values: np.ndarray,
    quantized_multiplier: int | np.ndarray,
    shift: int | np.ndarray,
) -> np.ndarray:
    """Apply a quantized real multiplier to int32 accumulators."""
    array = np.asarray(values, dtype=np.int32)
    multiplier = np.asarray(quantized_multiplier, dtype=np.int32)
    shift_array = np.asarray(shift, dtype=np.int32)
    left_shift = np.maximum(shift_array, 0)
    right_shift = np.maximum(-shift_array, 0)
    shifted = array.astype(np.int64) << left_shift.astype(np.int64)
    # Saturate the left-shifted value into int32 before the doubling mul.
    int32_max = np.int64(np.iinfo(np.int32).max)
    int32_min = np.int64(np.iinfo(np.int32).min)
    shifted = np.clip(shifted, int32_min, int32_max).astype(np.int32)
    high = saturating_rounding_doubling_high_mul(shifted, multiplier)
    if np.ndim(right_shift) == 0:
        return rounding_divide_by_pot(high, int(right_shift))
    out = np.empty_like(high)
    for index in np.unique(right_shift):
        mask = right_shift == index
        out[mask] = rounding_divide_by_pot(high[mask], int(index))
    return out


def clamp_to_qmax(values: np.ndarray, qmax: int) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=np.int32), -qmax, qmax).astype(np.int8)
