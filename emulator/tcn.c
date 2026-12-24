/* Static-allocation integer TCN. Weights are bound from the Stage 3 headers. */

#include "tcn.h"

#include "requant.h"

#include <stdint.h>

static int8_t unpack_nibble(uint8_t packed, int high) {
    int8_t nibble = high ? (int8_t)(packed >> 4) : (int8_t)(packed & 0x0F);
    if (nibble >= 8) {
        nibble = (int8_t)(nibble - 16);
    }
    return nibble;
}

static void layer_reset(TcnLayerState *layer) {
    int i;
    int n = layer->delay_len * layer->in_channels;
    layer->delay_pos = 0;
    for (i = 0; i < n; ++i) {
        layer->delay[i] = 0;
    }
}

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
) {
    int o;
    int i;
    int tap;
    layer->in_channels = in_channels;
    layer->out_channels = out_channels;
    layer->kernel = kernel;
    layer->dilation = dilation;
    layer->relu = relu;
    layer->packed4 = packed4;
    layer->weights = weights;
    layer->weights_packed = weights_packed;
    layer->bias = bias;
    layer->mul = mul;
    layer->shift = shift;
    layer->delay_len = (kernel - 1) * dilation;
    if (layer->delay_len < 1) {
        layer->delay_len = 1;
    }
    for (o = 0; o < out_channels; ++o) {
        for (i = 0; i < in_channels; ++i) {
            for (tap = 0; tap < kernel; ++tap) {
                int src = (o * in_channels + i) * kernel + tap;
                int dst = (o * kernel + tap) * in_channels + i;
                int8_t value;
                if (packed4) {
                    value = unpack_nibble(weights_packed[src >> 1], src & 1);
                } else {
                    value = weights[src];
                }
                layer->weights_exec[dst] = value;
            }
        }
    }
    layer_reset(layer);
}

void tcn_reset(TcnState *state) {
    int i;
    for (i = 0; i < state->n_layers; ++i) {
        layer_reset(&state->layers[i]);
    }
    layer_reset(&state->head);
    state->have_head = 0;
    for (i = 0; i < 6; ++i) {
        state->last_head[i] = 0;
    }
}

static const int8_t *delay_ptr(const TcnLayerState *layer, int lag) {
    int pos = layer->delay_pos - lag;
    if (pos < 0) {
        pos += layer->delay_len;
    }
    return &layer->delay[pos * layer->in_channels];
}

static void delay_push(TcnLayerState *layer, const int8_t *sample) {
    int c;
    int8_t *slot = &layer->delay[layer->delay_pos * layer->in_channels];
    for (c = 0; c < layer->in_channels; ++c) {
        slot[c] = sample[c];
    }
    layer->delay_pos += 1;
    if (layer->delay_pos >= layer->delay_len) {
        layer->delay_pos = 0;
    }
}

static void conv_step(TcnLayerState *layer, const int8_t *input, int8_t *output, int qmax) {
    int o;
    int tap;
    int i;
    int in_channels = layer->in_channels;
    int kernel = layer->kernel;
    for (o = 0; o < layer->out_channels; ++o) {
        int32_t acc = layer->bias[o];
        const int8_t *wrow = &layer->weights_exec[o * kernel * in_channels];
        for (tap = 0; tap < kernel; ++tap) {
            int lag = (kernel - 1 - tap) * layer->dilation;
            const int8_t *x = (lag == 0) ? input : delay_ptr(layer, lag);
            const int8_t *wt = wrow + tap * in_channels;
            for (i = 0; i < in_channels; ++i) {
                acc += (int32_t)x[i] * (int32_t)wt[i];
            }
        }
        acc = requant_multiply_by_quantized_multiplier(acc, layer->mul[o], layer->shift[o]);
        output[o] = requant_clamp_int8(acc, qmax, layer->relu);
    }
    delay_push(layer, input);
}

void tcn_step_codes(TcnState *state, const int8_t input[6], int8_t head[6]) {
    int8_t hidden_a[16];
    int8_t hidden_b[16];
    int8_t *src = hidden_a;
    int8_t *dst = hidden_b;
    int i;
    conv_step(&state->layers[0], input, src, state->act_qmax);
    for (i = 1; i < state->n_layers; ++i) {
        conv_step(&state->layers[i], src, dst, state->act_qmax);
        {
            int8_t *tmp = src;
            src = dst;
            dst = tmp;
        }
    }
    conv_step(&state->head, src, head, state->act_qmax);
    for (i = 0; i < 6; ++i) {
        state->last_head[i] = head[i];
    }
    state->have_head = 1;
}

void tcn_step_sample(TcnState *state, const double sample[6], int8_t head[6]) {
    int8_t codes[6];
    int i;
    for (i = 0; i < state->n_in; ++i) {
        double scaled = (sample[i] - state->norm_mean[i]) / state->norm_std[i];
        codes[i] = requant_quantize_f64(scaled, state->input_scale, state->act_qmax);
    }
    tcn_step_codes(state, codes, head);
}

void tcn_dequant(const TcnState *state, const int8_t head[6], double out[6]) {
    int i;
    for (i = 0; i < 6; ++i) {
        double normalized = (double)head[i] * state->head_scale;
        out[i] = normalized * state->norm_std[i] + state->norm_mean[i];
    }
}
