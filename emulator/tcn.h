#ifndef EMULATOR_TCN_H
#define EMULATOR_TCN_H

#include <stdint.h>

#define TCN_MAX_DELAY 160
#define TCN_MAX_WEIGHTS 1280

typedef struct {
    int in_channels;
    int out_channels;
    int kernel;
    int dilation;
    int relu;
    int packed4;
    const int8_t *weights;
    const uint8_t *weights_packed;
    const int32_t *bias;
    const int32_t *mul;
    const int32_t *shift;
    int delay_len;
    int delay_pos;
    int8_t delay[TCN_MAX_DELAY * 16];
    int8_t weights_exec[TCN_MAX_WEIGHTS];
} TcnLayerState;

typedef struct {
    int n_in;
    int n_out;
    int hidden;
    int n_layers;
    int act_qmax;
    double input_scale;
    double head_scale;
    double norm_mean[6];
    double norm_std[6];
    TcnLayerState layers[6];
    TcnLayerState head;
    int8_t last_head[6];
    int have_head;
} TcnState;

void tcn_reset(TcnState *state);
void tcn_load_int8(TcnState *state);
void tcn_load_int4(TcnState *state);
void tcn_bind_layer(
    TcnLayerState *layer,
    int in_channels,
    int out_channels,
    int kernel,
    int dilation,
    int relu,
    int packed4,
    const int8_t *weights,
    const uint8_t *weights_packed,
    const int32_t *bias,
    const int32_t *mul,
    const int32_t *shift
);
void tcn_step_codes(TcnState *state, const int8_t input[6], int8_t head[6]);
void tcn_step_sample(TcnState *state, const double sample[6], int8_t head[6]);
void tcn_dequant(const TcnState *state, const int8_t head[6], double out[6]);

#endif
