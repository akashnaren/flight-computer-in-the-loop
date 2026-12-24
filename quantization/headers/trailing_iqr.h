#ifndef TRAILING_IQR_H
#define TRAILING_IQR_H

#include <stdint.h>

#define IQR_WINDOW 20160
#define IQR_N_CHANNELS 6
#define IQR_POST_K 1
#define IQR_POST_EXTEND 2
#define IQR_VALUE_SCALE 1000000
#define IQR_SCOPE_SUM 1
static const int32_t IQR_ALPHA_NUM = 6000;
static const int32_t IQR_BETA_NUM = 6000;
static const int32_t IQR_ALPHA_DEN = 1000;
/* Fence: sample < Q1 - beta * IQR or sample > Q3 + alpha * IQR. */
/* Quartiles use the same linear rank as numpy.quantile on the trailing window. */

#endif /* TRAILING_IQR_H */
