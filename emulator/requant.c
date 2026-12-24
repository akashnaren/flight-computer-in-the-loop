/* Integer requantization matching quantization/params.py. */

#include "requant.h"

#include <stdint.h>

static int64_t saturating_rounding_doubling_high_mul(int32_t left, int32_t right) {
    int overflow = (left == (int32_t)0x80000000) && (right == (int32_t)0x80000000);
    int64_t product = (int64_t)left * (int64_t)right;
    int64_t nudge = (product >= 0) ? (int64_t)(1 << 30) : (int64_t)(1 - (1 << 30));
    int64_t adjusted = product + nudge;
    int64_t doubled;
    if (adjusted >= 0) {
        doubled = adjusted / ((int64_t)1 << 31);
    } else {
        doubled = -((-adjusted) / ((int64_t)1 << 31));
    }
    if (overflow) {
        return 2147483647;
    }
    return doubled;
}

static int32_t rounding_divide_by_pot(int32_t value, int exponent) {
    int32_t mask;
    int32_t remainder;
    int32_t threshold;
    int32_t floor_shifted;
    if (exponent <= 0) {
        return value;
    }
    mask = (1 << exponent) - 1;
    remainder = value & mask;
    threshold = (mask >> 1) + (value < 0);
    floor_shifted = value >> exponent;
    return floor_shifted + (remainder > threshold);
}

int32_t requant_multiply_by_quantized_multiplier(int32_t value, int32_t multiplier, int32_t shift) {
    int32_t left_shift = shift > 0 ? shift : 0;
    int32_t right_shift = shift < 0 ? -shift : 0;
    int64_t shifted = ((int64_t)value) << left_shift;
    int32_t clipped;
    int64_t high;
    if (shifted > 2147483647) {
        clipped = 2147483647;
    } else if (shifted < -2147483648LL) {
        clipped = (int32_t)0x80000000;
    } else {
        clipped = (int32_t)shifted;
    }
    high = saturating_rounding_doubling_high_mul(clipped, multiplier);
    return rounding_divide_by_pot((int32_t)high, right_shift);
}

int8_t requant_clamp_int8(int32_t value, int32_t qmax, int relu) {
    if (value > qmax) {
        value = qmax;
    }
    if (value < -qmax) {
        value = -qmax;
    }
    if (relu && value < 0) {
        value = 0;
    }
    return (int8_t)value;
}

/* Round-to-nearest, ties to even, matching numpy.rint. */
static double rint_ties_even(double x) {
    double floor_x;
    double frac;
    int64_t truncated;
    if (x >= 0.0) {
        truncated = (int64_t)x;
        floor_x = (double)truncated;
        frac = x - floor_x;
        if (frac > 0.5) {
            return floor_x + 1.0;
        }
        if (frac < 0.5) {
            return floor_x;
        }
        if ((truncated & 1) == 0) {
            return floor_x;
        }
        return floor_x + 1.0;
    }
    truncated = (int64_t)x;
    floor_x = (double)truncated;
    frac = floor_x - x;
    if (frac > 0.5) {
        return floor_x - 1.0;
    }
    if (frac < 0.5) {
        return floor_x;
    }
    if ((truncated & 1) == 0) {
        return floor_x;
    }
    return floor_x - 1.0;
}

int8_t requant_quantize_f64(double value, double scale, int32_t qmax) {
    double rounded = rint_ties_even(value / scale);
    int32_t q;
    if (rounded > (double)qmax) {
        q = qmax;
    } else if (rounded < (double)(-qmax)) {
        q = -qmax;
    } else {
        q = (int32_t)rounded;
    }
    return (int8_t)q;
}
