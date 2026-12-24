#ifndef EMULATOR_IQR_H
#define EMULATOR_IQR_H

#include <stdint.h>

void iqr_reset(void);
void iqr_step(const double sample[6], uint8_t alarms[6]);

#endif
