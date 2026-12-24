#include "tcn.h"

#include "tcn_int4.h"

void tcn_load_int4(TcnState *state) {
    int i;
    state->n_in = TCN_N_IN;
    state->n_out = TCN_N_OUT;
    state->hidden = TCN_HIDDEN;
    state->n_layers = TCN_N_LAYERS;
    state->act_qmax = TCN_ACT_QMAX;
    state->input_scale = (double)TCN_INPUT_SCALE;
    state->head_scale = (double)TCN_HEAD_SCALE;
    for (i = 0; i < 6; ++i) {
        state->norm_mean[i] = (double)TCN_NORM_MEAN[i];
        state->norm_std[i] = (double)TCN_NORM_STD[i];
    }
    tcn_bind_layer(&state->layers[0], TCN_N_IN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[0], 1, 1, 0, tcn_l0_w_packed, tcn_l0_b, tcn_l0_mul, tcn_l0_shift);
    tcn_bind_layer(&state->layers[1], TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[1], 1, 1, 0, tcn_l1_w_packed, tcn_l1_b, tcn_l1_mul, tcn_l1_shift);
    tcn_bind_layer(&state->layers[2], TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[2], 1, 1, 0, tcn_l2_w_packed, tcn_l2_b, tcn_l2_mul, tcn_l2_shift);
    tcn_bind_layer(&state->layers[3], TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[3], 1, 1, 0, tcn_l3_w_packed, tcn_l3_b, tcn_l3_mul, tcn_l3_shift);
    tcn_bind_layer(&state->layers[4], TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[4], 1, 1, 0, tcn_l4_w_packed, tcn_l4_b, tcn_l4_mul, tcn_l4_shift);
    tcn_bind_layer(&state->layers[5], TCN_HIDDEN, TCN_HIDDEN, TCN_KERNEL, TCN_DILATIONS[5], 1, 1, 0, tcn_l5_w_packed, tcn_l5_b, tcn_l5_mul, tcn_l5_shift);
    tcn_bind_layer(&state->head, TCN_HIDDEN, TCN_N_OUT, 1, 1, 0, 1, 0, tcn_head_w_packed, tcn_head_b, tcn_head_mul, tcn_head_shift);
    tcn_reset(state);
}
