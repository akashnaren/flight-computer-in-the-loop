#ifndef EMULATOR_UART_H
#define EMULATOR_UART_H

#include <stdint.h>

void io_init(void);
void io_write(const void *data, int n);
void io_read(void *data, int n);
void io_halt(void);

#endif
