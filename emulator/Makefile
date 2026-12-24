ROOT := $(abspath ..)
HEADER_DIR := $(ROOT)/quantization/headers
OUT := $(ROOT)/emulator/out

RV_CC := riscv64-unknown-elf-gcc
RV_OBJDUMP := riscv64-unknown-elf-objdump
RV_SIZE := riscv64-unknown-elf-size
HOST_CC := gcc

ARCH := -march=rv32im_zicsr -mabi=ilp32
RV_CFLAGS := $(ARCH) -O3 -g0 -ffreestanding -fno-builtin -nostdlib -static -Wall -Wextra -Werror -I$(HEADER_DIR) -I.
HOST_CFLAGS := -O3 -g0 -Wall -Wextra -Werror -DHOST -I$(HEADER_DIR) -I.

COMMON := requant.c tcn.c tcn_int8_bind.c tcn_int4_bind.c iqr.c firmware.c
RV_SRC := start.S uart.c runtime.c $(COMMON)
HOST_SRC := host_io.c $(COMMON)

.PHONY: all host riscv clean

all: host riscv

$(OUT):
	mkdir -p $(OUT)

host: $(OUT)
	$(HOST_CC) $(HOST_CFLAGS) $(HOST_SRC) -o $(OUT)/stage4_host

riscv: $(OUT)
	$(RV_CC) $(RV_CFLAGS) -T linker.ld $(RV_SRC) -lgcc -o $(OUT)/stage4_rv32.elf
	$(RV_SIZE) -A $(OUT)/stage4_rv32.elf > $(OUT)/stage4_rv32.size
	$(RV_OBJDUMP) -d $(OUT)/stage4_rv32.elf > $(OUT)/stage4_rv32.dump

clean:
	rm -rf $(OUT)
