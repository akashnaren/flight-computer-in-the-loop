/* NS16550 UART on the QEMU virt machine, MMIO 0x10000000. */

#include "uart.h"

#include <stdint.h>

#define UART0 ((volatile uint8_t *)0x10000000u)
#define UART_THR 0
#define UART_RBR 0
#define UART_LSR 5
#define UART_LSR_RX 0x01
#define UART_LSR_TX 0x20

void io_init(void) {}

void io_write(const void *data, int n) {
    const uint8_t *bytes = (const uint8_t *)data;
    int i;
    for (i = 0; i < n; ++i) {
        while ((UART0[UART_LSR] & UART_LSR_TX) == 0) {
        }
        UART0[UART_THR] = bytes[i];
    }
}

void io_read(void *data, int n) {
    uint8_t *bytes = (uint8_t *)data;
    int i;
    for (i = 0; i < n; ++i) {
        while ((UART0[UART_LSR] & UART_LSR_RX) == 0) {
        }
        bytes[i] = UART0[UART_RBR];
    }
}

void io_halt(void) {
    volatile uint32_t *finisher = (volatile uint32_t *)0x100000u;
    *finisher = 0x5555u;
    for (;;) {
    }
}
