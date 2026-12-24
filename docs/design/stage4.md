# Stage 4 design record

This note is the design record for running the Stage 3 integer TCN on an emulated flight-class CPU. Each section says what was built, the choice that was made, the alternatives that were rejected, and any deviation. The measured numbers are from `python -m pipeline.stage4 --data-dir data --no-download` on this machine. They were not adjusted.

RISC-V is a stand-in. ESA flight heritage is SPARC LEON. This stage does not claim a LEON port.

## Target, toolchain, and emulator

**Built.** A freestanding RV32IM + Zicsr image, `emulator/out/stage4_rv32.elf`, compiled by `riscv64-unknown-elf-gcc` 13.2.0 with `-march=rv32im_zicsr -mabi=ilp32 -O3 -ffreestanding -nostdlib`. There is no FPU. Input scaling, quantization of the six channels, and later dequantization use software `double`. The convolution hot path is int8×int8 into int32, then the Stage 3 gemmlowp/TFLite requant.

The required emulator is QEMU 8.2.2: `qemu-system-riscv32 -machine virt -cpu rv32 -bios none -nographic`. UART is the virt NS16550 at `0x10000000`. Cycle and instruction counts come from `rdcycle` / `rdinstret` around `tcn_step_sample` only.

Renode 1.17.1 is also used when the binary and `platforms/cpus/riscv_virt.repl` are present. That platform has DRAM at `0x80000000` and the same NS16550 address. The CPU model is `rv32imac`. The same ELF answered `PING` and matched Python int8 heads on the five 20000-row Mission 1 slices (`RENODE_HEAD_MISMATCH 0 of 600000`). A SiFive FE310 Renode platform was not a drop-in for this virt image.

**Choice.** QEMU virt is the required in-the-loop target because it is available, boots a freestanding ELF, and exposes a serial port the host can drive. Renode virt is the second emulator on the same memory map.

**Alternatives.** A SPARC LEON / GR740 port was rejected for this stage; the assignment asks for RISC-V first and names LEON as heritage. Compiling for RV32IMF was rejected because the integer kernel does not need an FPU, and virt `-cpu rv32` is the documented QEMU target. Streaming every Mission 1 sample over UART was rejected after a measured ~758 samples/s, which would take hours for the joined series. The firmware therefore reads a host-prepared blob from RAM and writes only the int8 heads on UART.

**Deviation.** QEMU `rdcycle` on this virt CPU tracks retired instructions closely (`69557.17040148906` cycles/sample vs `69626.35685287163` instructions/sample on the committed run). A previous successful run of the same image measured `69655.22108221154` cycles/sample. That is an emulator counter, not a pipeline-accurate LEON or flight RISC-V cycle model. Latency at 50 MHz and 100 MHz is a projection from those counters.

## Static firmware

**Built.** `emulator/` holds the kernel. There is no `malloc`, `calloc`, or heap. Weights are bound from `quantization/headers/tcn_int8.h` and packed `tcn_int4.h`. int4 nibbles are unpacked once into a static `weights_exec` buffer. The causal TCN keeps delay lines in `TcnState`. Trailing IQR from `trailing_iqr.h` keeps a 20160-sample sorted window for six channels plus the row sum, with values scaled by `1e6`.

The linker places code, rodata, BSS, and the stack in `0x80000000`–`0x81000000` (`LENGTH = 16M`, `_stack_top = 0x81000000`). Mission samples are loaded at `0x82000000`. An earlier map used a 128M firmware window with the stack at `0x88000000` and the blob at `0x81000000`. The downward stack then overlapped the blob near sample 2446668 and produced 1485 head-code mismatches on the joined series. Host C, which has no such map, already matched Python on all 14728322 rows. After the map fix, QEMU matched Python on the full joined series.

A host binary, `emulator/out/stage4_host`, builds the same C sources with `-DHOST` and talks over stdin/stdout. It is the unit-test path. It is not the flight image.

**Choice.** One streaming `tcn_step_sample` per 30-second grid row. Reset clears delay lines. The host sends normalization moments and scales as 14 float64 values so the firmware does not parse the C headers at runtime.

**Alternatives.** Dynamic allocation was rejected. Re-implementing a different integer recipe was rejected; the C kernel follows `quantization/integer.py` and `quantization/params.py`. Linking `runtime.c` into the host binary was rejected after it replaced libc `memcpy` and crashed the host tests. `runtime.c` is RISC-V only.

**Deviation.** Input quantization uses `double` and ties-to-even, matching `np.rint`. That is outside the integer convolution. Dequantization of the six heads, the absolute error, the 0.9995 quantile, and postprocess `k=3` extend 10 stay on the host, matching Stage 3.

## Protocol and Mission 1 loop

**Built.** `pipeline/stage4.py` builds the firmware, checks the Stage 1 gate, runs Python `integer_forward_sequence` on the joined train+test series, then runs the QEMU bulk path on that same series. It compares int8 heads, refits the Stage 3 quantile on nominal pre-test integer errors, postprocesses, and scores the QEMU alarms with unmodified `ESAScores`. int4 is checked on the same five 20000-row slices as int8. Renode, when present, repeats those int8 slices.

Slice windows restart the TCN at the slice start, so they check the kernel on real telemetry without carrying the full history. The full joined QEMU run is the bit-exact check that uses continuous state.

**Choice.** Score the QEMU int8 alarms. That is the Stage 3 deployment candidate. int4 is a parity check, not a second scored detector in this table.

**Alternatives.** Scoring only a slice was rejected; the assignment asks for end-to-end Mission 1 scores. Changing `ESAScores` was rejected.

**Deviation.** The trailing IQR C kernel is in the firmware and matches `models.iqr.alarms_from_rolling` on the host for a 20200-row window with an injected spike. Stage 4 does not re-score trailing IQR on the test split. The scored detector is the int8 TCN.

## Measured firmware size and timing

ELF sections from `riscv64-unknown-elf-size -A`:

| Section | Bytes |
| --- | ---: |
| `.text` | 18968 |
| `.rodata` | 13448 |
| `.data` | 0 |
| `.bss` | 1156388 |

Static RAM reported by the pipeline is `.data + .bss` = 1156388 bytes. Of that, `g_tcn` is 27392 bytes and the IQR symbols are 1128996 bytes. TCN-only static RAM, combined `.bss` minus the IQR symbols, is 27392 bytes. The 16M linker window also holds the stack; that stack is not included in the 1156388 figure.

QEMU bulk run on 14728322 joined rows. The first Stage 4 merge measured 69557.17040148906 cycles/sample. The Stage 5 re-run after the linker `PHDRS` split measured:

| Quantity | Value |
| --- | ---: |
| cycles total | 1037764456034 |
| instructions total | 1037877359054 |
| cycles / sample | 70460.46766454454 |
| instructions / sample | 70468.13337283093 |
| projected latency at 50 MHz | 0.001409209353290891 s |
| margin vs 30 s cadence at 50 MHz | 21288.53312670808 |
| projected latency at 100 MHz | 0.0007046046766454455 s |
| margin vs 30 s cadence at 100 MHz | 42577.06625341616 |

The projected latency is far below the 30-second telemetry cadence on both clocks. That margin uses the QEMU instruction-like cycle counter. A real flight CPU with caches, wait states, and a different ISA will not match these numbers.

## Parity and scores

Stage 1 gate, unmodified: Global STD5 combined `0.25268680372486935`. `GATE_OK True`.

QEMU int8 heads vs `quantization/integer.py` on the joined series: `HEAD_MISMATCH 0 of 88369932`. Five int8 slices: `SLICE_HEAD_MISMATCH 0 of 600000`. Five int4 slices: `INT4_HEAD_MISMATCH 0 of 600000`. Alarms: `ALARM_MISMATCH 0 of 44184966`. Renode int8 slices: `RENODE_HEAD_MISMATCH 0 of 600000`.

QEMU int8 test scores, unmodified `ESAScores`:

| Mode | F0.5 | Precision | Recall | Rare hits |
| --- | ---: | ---: | ---: | ---: |
| combined | 0.13213662427737718 | 0.12763395544170938 | 0.15384615384615385 | 6/36 |
| anomalies-only | 0.0628360107766549 | 0.05530804735807407 | 0.13793103448275862 | 6/36 |

These match the Stage 3 int8 PTQ figures. The literal table is `results/stage4_results.csv`.

## Known limits

- RISC-V QEMU/Renode virt is not a SPARC LEON board and not a radiation-hardened flight computer.
- QEMU cycle counts on this run are essentially retired instructions. They are not a substitute for a cycle-accurate LEON model.
- The full joined series was run on QEMU. Renode was run on the five 20000-row slices, not on all 14728322 rows.
- int4 was checked for slice parity only. The scored Stage 4 detector is int8.
- Trailing IQR is implemented and host-checked. It is not the scored Stage 4 detector.
- Soft-float `double` is used to turn each raw sample into int8 codes. The convolution itself stays integer.
- Stage 5 split the ELF into an RX `LOAD` and an RW `LOAD` with linker `PHDRS`. The Stage 4 image as first merged had one RWX `LOAD`.
- UART is a lab console on the virt machines. It is not a spacecraft bus model.
