/* Host stdio stand-in for the UART, used by unit tests. */

#include "uart.h"

#include <stdio.h>
#include <stdlib.h>

void io_init(void) {
    setvbuf(stdin, NULL, _IONBF, 0);
    setvbuf(stdout, NULL, _IONBF, 0);
}

void io_write(const void *data, int n) {
    if (fwrite(data, 1, (size_t)n, stdout) != (size_t)n) {
        exit(2);
    }
}

void io_read(void *data, int n) {
    if (fread(data, 1, (size_t)n, stdin) != (size_t)n) {
        exit(3);
    }
}

void io_halt(void) {
    exit(0);
}
