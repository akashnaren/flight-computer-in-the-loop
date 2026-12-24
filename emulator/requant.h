#ifndef EMULATOR_REQUANT_H
#define EMULATOR_REQUANT_H

#include <stdint.h>

int32_t requant_multiply_by_quantized_multiplier(int32_t value, int32_t multiplier, int32_t shift);
int8_t requant_clamp_int8(int32_t value, int32_t qmax, int relu);
int8_t requant_quantize_f64(double value, double scale, int32_t qmax);

#endif
