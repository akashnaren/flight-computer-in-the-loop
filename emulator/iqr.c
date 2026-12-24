/* Trailing IQR with static sorted windows. Quartiles match numpy.quantile linear. */

#include "iqr.h"

#include "trailing_iqr.h"

#include <stdint.h>

#define IQR_SERIES 7

static int32_t g_ring[IQR_SERIES][IQR_WINDOW];
static int32_t g_sorted[IQR_SERIES][IQR_WINDOW];
static int g_count;
static int g_pos;
static uint8_t g_hist[IQR_POST_K][6];
static int g_hist_pos;
static int g_extend_left[6];

static int32_t scale_value(double value) {
    double scaled = value * (double)IQR_VALUE_SCALE;
    if (scaled >= 0.0) {
        return (int32_t)(scaled + 0.5);
    }
    return (int32_t)(scaled - 0.5);
}

static int lower_bound(const int32_t *sorted, int n, int32_t value) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (sorted[mid] < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void sorted_insert(int32_t *sorted, int n, int32_t value) {
    int i = lower_bound(sorted, n, value);
    int j;
    for (j = n; j > i; --j) {
        sorted[j] = sorted[j - 1];
    }
    sorted[i] = value;
}

static void sorted_remove(int32_t *sorted, int n, int32_t value) {
    int i = lower_bound(sorted, n, value);
    int j;
    for (j = i; j < n - 1; ++j) {
        sorted[j] = sorted[j + 1];
    }
}

static double interpolated(const int32_t *sorted, int m, double q) {
    double idx;
    int lo;
    int hi;
    double left;
    double right;
    if (m <= 1) {
        return (double)sorted[0];
    }
    idx = q * (double)(m - 1);
    lo = (int)idx;
    hi = lo;
    if ((double)lo < idx) {
        hi = lo + 1;
    }
    left = (double)sorted[lo];
    right = (double)sorted[hi];
    return left + (idx - (double)lo) * (right - left);
}

void iqr_reset(void) {
    int s;
    int c;
    int k;
    g_count = 0;
    g_pos = 0;
    g_hist_pos = 0;
    for (s = 0; s < IQR_SERIES; ++s) {
        int i;
        for (i = 0; i < IQR_WINDOW; ++i) {
            g_ring[s][i] = 0;
            g_sorted[s][i] = 0;
        }
    }
    for (k = 0; k < IQR_POST_K; ++k) {
        for (c = 0; c < 6; ++c) {
            g_hist[k][c] = 0;
        }
    }
    for (c = 0; c < 6; ++c) {
        g_extend_left[c] = 0;
    }
}

void iqr_step(const double sample[6], uint8_t alarms[6]) {
    int32_t scaled[6];
    int32_t sum = 0;
    int c;
    int s;
    uint8_t raw[6];
    uint8_t kept[6];
    int32_t values[IQR_SERIES];

    for (c = 0; c < 6; ++c) {
        scaled[c] = scale_value(sample[c]);
        sum += scaled[c];
        values[c] = scaled[c];
    }
    values[6] = sum;

    if (g_count == IQR_WINDOW) {
        for (s = 0; s < IQR_SERIES; ++s) {
            sorted_remove(g_sorted[s], IQR_WINDOW, g_ring[s][g_pos]);
        }
        for (s = 0; s < IQR_SERIES; ++s) {
            g_ring[s][g_pos] = values[s];
            sorted_insert(g_sorted[s], IQR_WINDOW - 1, values[s]);
        }
    } else {
        for (s = 0; s < IQR_SERIES; ++s) {
            g_ring[s][g_pos] = values[s];
            sorted_insert(g_sorted[s], g_count, values[s]);
        }
    }
    if (g_count < IQR_WINDOW) {
        g_count += 1;
    }
    g_pos += 1;
    if (g_pos >= IQR_WINDOW) {
        g_pos = 0;
    }

    {
        double q1 = interpolated(g_sorted[6], g_count, 0.25);
        double q3 = interpolated(g_sorted[6], g_count, 0.75);
        double iqr = q3 - q1;
        double lower = q1 - ((double)IQR_BETA_NUM / (double)IQR_ALPHA_DEN) * iqr;
        double upper = q3 + ((double)IQR_ALPHA_NUM / (double)IQR_ALPHA_DEN) * iqr;
        uint8_t flag = ((double)sum < lower || (double)sum > upper) ? 1 : 0;
        for (c = 0; c < 6; ++c) {
            raw[c] = flag;
        }
    }

    for (c = 0; c < 6; ++c) {
        g_hist[g_hist_pos][c] = raw[c];
    }
    g_hist_pos += 1;
    if (g_hist_pos >= IQR_POST_K) {
        g_hist_pos = 0;
    }
    for (c = 0; c < 6; ++c) {
        int k;
        int all = 1;
        if (IQR_POST_K <= 1) {
            kept[c] = raw[c];
        } else {
            /* Persistence uses the last k raw flags, including this sample. */
            int seen = 0;
            for (k = 0; k < IQR_POST_K; ++k) {
                seen += g_hist[k][c];
            }
            /* Until k samples exist, require_k keeps zeros. */
            kept[c] = (seen == IQR_POST_K) ? 1 : 0;
            (void)all;
        }
        if (kept[c]) {
            g_extend_left[c] = IQR_POST_EXTEND;
            alarms[c] = 1;
        } else if (g_extend_left[c] > 0) {
            alarms[c] = 1;
            g_extend_left[c] -= 1;
        } else {
            alarms[c] = 0;
        }
    }
}
