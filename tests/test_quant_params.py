import math

import numpy as np

from quantization.pack import pack_int4, unpack_int4
from quantization.params import (
    INT4_QMAX,
    INT8_QMAX,
    dequantize_symmetric,
    multiply_by_quantized_multiplier,
    quantize_multiplier,
    quantize_symmetric,
    rounding_divide_by_pot,
    saturating_rounding_doubling_high_mul,
    symmetric_scale,
)


def test_symmetric_scale_uses_qmax_and_zero_peak_is_unit():
    spec = symmetric_scale(2.54, INT8_QMAX)
    assert spec.zero_point == 0
    assert spec.scale == 2.54 / 127
    zero = symmetric_scale(0.0, INT8_QMAX)
    assert zero.scale == 1.0


def test_quantize_round_trip_stays_inside_half_scale():
    spec = symmetric_scale(1.0, INT8_QMAX)
    values = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
    quantized = quantize_symmetric(values, spec)
    restored = dequantize_symmetric(quantized, spec)
    assert quantized.dtype == np.int8
    assert np.max(np.abs(restored - values)) <= spec.scale / 2 + 1e-12
    assert int(quantized[0]) == -127
    assert int(quantized[-1]) == 127


def test_int4_clips_to_seven():
    spec = symmetric_scale(7.0, INT4_QMAX)
    quantized = quantize_symmetric(np.array([-9.0, 9.0]), spec)
    assert quantized.tolist() == [-7, 7]


def test_quantize_multiplier_matches_frexp_decomposition():
    real = 0.0123
    multiplier, shift = quantize_multiplier(real)
    significand, expected_shift = math.frexp(real)
    assert shift == expected_shift
    reconstructed = (multiplier / float(1 << 31)) * (2 ** shift)
    assert abs(reconstructed - real) / real < 1e-6
    zero_m, zero_s = quantize_multiplier(0.0)
    assert (zero_m, zero_s) == (0, 0)


def test_integer_requant_matches_float_rounding_on_small_values():
    real = 0.25
    multiplier, shift = quantize_multiplier(real)
    values = np.array([-1000, -3, 0, 3, 1000], dtype=np.int32)
    integer = multiply_by_quantized_multiplier(values, multiplier, shift)
    expected = np.rint(values.astype(np.float64) * real).astype(np.int32)
    assert np.array_equal(integer, expected)


def test_rounding_divide_by_pot_ties_away_from_zero():
    values = np.array([3, -3, 4, -4], dtype=np.int32)
    divided = rounding_divide_by_pot(values, 1)
    assert divided.tolist() == [2, -2, 2, -2]


def test_doubling_high_mul_of_half():
    left = np.array([1 << 30], dtype=np.int32)
    right = np.array([1 << 30], dtype=np.int32)
    high = saturating_rounding_doubling_high_mul(left, right)
    assert int(high[0]) == (1 << 29)


def test_int4_pack_round_trip_including_negatives():
    values = np.array([-7, -1, 0, 3, 7, -8], dtype=np.int8)
    packed = pack_int4(values)
    restored = unpack_int4(packed, len(values))
    assert restored.tolist() == values.tolist()
    assert packed.size == 3
