/* Periodic inference task. Host sends samples; the core returns heads. */

#include "iqr.h"
#include "requant.h"
#include "tcn.h"
#include "uart.h"

#include <stdint.h>

enum {
    CMD_PING = 1,
    CMD_LOAD_INT8 = 2,
    CMD_LOAD_INT4 = 3,
    CMD_RESET = 4,
    CMD_SET_F64 = 5,
    CMD_STEP = 6,
    CMD_BATCH = 7,
    CMD_IQR_RESET = 8,
    CMD_IQR_STEP = 9,
    CMD_IQR_BATCH = 10,
    CMD_HALT = 11,
    CMD_REQUANT = 12,
    CMD_BULK_RAM = 13
};

/* Above the 16 MiB firmware window so the downward stack cannot overwrite samples. */
#define BULK_RAM ((volatile uint8_t *)0x82000000u)

static TcnState g_tcn;

static uint64_t read_cycles(void) {
#ifdef HOST
    return 0;
#else
    uint32_t hi0;
    uint32_t lo;
    uint32_t hi1;
    do {
        __asm__ volatile("rdcycleh %0" : "=r"(hi0));
        __asm__ volatile("rdcycle %0" : "=r"(lo));
        __asm__ volatile("rdcycleh %0" : "=r"(hi1));
    } while (hi0 != hi1);
    return ((uint64_t)hi0 << 32) | lo;
#endif
}

static uint64_t read_instret(void) {
#ifdef HOST
    return 0;
#else
    uint32_t hi0;
    uint32_t lo;
    uint32_t hi1;
    do {
        __asm__ volatile("rdinstreth %0" : "=r"(hi0));
        __asm__ volatile("rdinstret %0" : "=r"(lo));
        __asm__ volatile("rdinstreth %0" : "=r"(hi1));
    } while (hi0 != hi1);
    return ((uint64_t)hi0 << 32) | lo;
#endif
}

static void write_u64(uint64_t value) {
    io_write(&value, 8);
}

static uint32_t read_u32(void) {
    uint32_t value = 0;
    io_read(&value, 4);
    return value;
}

static void handle_set_f64(void) {
    double packed[14];
    int i;
    io_read(packed, (int)sizeof(packed));
    for (i = 0; i < 6; ++i) {
        g_tcn.norm_mean[i] = packed[i];
        g_tcn.norm_std[i] = packed[6 + i];
    }
    g_tcn.input_scale = packed[12];
    g_tcn.head_scale = packed[13];
}

static void handle_step(void) {
    double sample[6];
    int8_t head[6];
    uint64_t c0;
    uint64_t c1;
    uint64_t i0;
    uint64_t i1;
    io_read(sample, (int)sizeof(sample));
    c0 = read_cycles();
    i0 = read_instret();
    tcn_step_sample(&g_tcn, sample, head);
    i1 = read_instret();
    c1 = read_cycles();
    io_write(head, 6);
    write_u64(c1 - c0);
    write_u64(i1 - i0);
}

static void handle_batch(void) {
    uint32_t n = read_u32();
    uint32_t t;
    uint64_t cycles = 0;
    uint64_t instret = 0;
    for (t = 0; t < n; ++t) {
        double sample[6];
        int8_t head[6];
        uint64_t c0;
        uint64_t i0;
        io_read(sample, (int)sizeof(sample));
        c0 = read_cycles();
        i0 = read_instret();
        tcn_step_sample(&g_tcn, sample, head);
        cycles += read_cycles() - c0;
        instret += read_instret() - i0;
        io_write(head, 6);
    }
    write_u64(cycles);
    write_u64(instret);
}

static void handle_iqr_step(void) {
    double sample[6];
    uint8_t alarms[6];
    io_read(sample, (int)sizeof(sample));
    iqr_step(sample, alarms);
    io_write(alarms, 6);
}

static void handle_iqr_batch(void) {
    uint32_t n = read_u32();
    uint32_t t;
    for (t = 0; t < n; ++t) {
        double sample[6];
        uint8_t alarms[6];
        io_read(sample, (int)sizeof(sample));
        iqr_step(sample, alarms);
        io_write(alarms, 6);
    }
}

static uint32_t load_u32_ram(const volatile uint8_t *base) {
    return (uint32_t)base[0]
        | ((uint32_t)base[1] << 8)
        | ((uint32_t)base[2] << 16)
        | ((uint32_t)base[3] << 24);
}

static void handle_bulk_ram(void) {
    uint32_t n = load_u32_ram(BULK_RAM);
    uint32_t t;
    uint64_t cycles = 0;
    uint64_t instret = 0;
    const volatile uint8_t *cursor = BULK_RAM + 4;
    for (t = 0; t < n; ++t) {
        double sample[6];
        int8_t head[6];
        uint64_t c0;
        uint64_t i0;
        int b;
        uint8_t *dst = (uint8_t *)sample;
        for (b = 0; b < (int)sizeof(sample); ++b) {
            dst[b] = cursor[b];
        }
        cursor += sizeof(sample);
        c0 = read_cycles();
        i0 = read_instret();
        tcn_step_sample(&g_tcn, sample, head);
        cycles += read_cycles() - c0;
        instret += read_instret() - i0;
        io_write(head, 6);
    }
    write_u64(cycles);
    write_u64(instret);
}

static void handle_requant(void) {
    int32_t packed[3];
    int32_t out;
    io_read(packed, 12);
    out = requant_multiply_by_quantized_multiplier(packed[0], packed[1], packed[2]);
    io_write(&out, 4);
}

int main(void) {
    io_init();
    tcn_load_int8(&g_tcn);
    iqr_reset();
    for (;;) {
        uint8_t cmd = 0;
        io_read(&cmd, 1);
        switch (cmd) {
        case CMD_PING: {
            const char pong[4] = {'P', 'O', 'N', 'G'};
            io_write(pong, 4);
            break;
        }
        case CMD_LOAD_INT8:
            tcn_load_int8(&g_tcn);
            break;
        case CMD_LOAD_INT4:
            tcn_load_int4(&g_tcn);
            break;
        case CMD_RESET:
            tcn_reset(&g_tcn);
            break;
        case CMD_SET_F64:
            handle_set_f64();
            break;
        case CMD_STEP:
            handle_step();
            break;
        case CMD_BATCH:
            handle_batch();
            break;
        case CMD_IQR_RESET:
            iqr_reset();
            break;
        case CMD_IQR_STEP:
            handle_iqr_step();
            break;
        case CMD_IQR_BATCH:
            handle_iqr_batch();
            break;
        case CMD_REQUANT:
            handle_requant();
            break;
        case CMD_BULK_RAM:
            handle_bulk_ram();
            break;
        case CMD_HALT:
            io_halt();
            break;
        default:
            io_halt();
            break;
        }
    }
}
