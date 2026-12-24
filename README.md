# Flight Computer in the Loop

Shrinking a spacecraft telemetry anomaly detector to run on an emulated flight computer.

## How it works

The project takes an anomaly detector for spacecraft telemetry and reduces it to fit the limits of a flight computer. The reduced model runs on an emulated target, so its behavior can be checked in the loop before any flight hardware is involved.

The repository contains the Stage 1 evaluation pipeline, the Stage 2 causal detectors, the Stage 3 integer quantization of the TCN, the Stage 4 RISC-V emulation of that integer kernel, and the Stage 5 audit that checks those stages against each other.

RISC-V is a flight-class stand-in. ESA heritage is SPARC LEON.

## Stage 1

Stage 1 loads ESA-ADB v2 Mission 1, resamples it the way the benchmark does, and scores the Global STD baseline with the official ESA scorer. Run it with:

```bash
python -m pipeline.stage1 --data-dir data
```

Gate: Global STD5, combined mode, scores 0.2527 against the published 0.253. Design notes are in [docs/design/stage1.md](docs/design/stage1.md).

## Stage 2

Stage 2 adds causal detectors for the lightweight channels (IQR fences, a small TCN, the published Telemanom-ESA weights) and chooses between them on walk-forward blocks inside the training period, never on the test set. Run it with:

```bash
python -m pipeline.stage2 --data-dir data
```

The selected detector is a trailing IQR (test combined 0.5438, anomalies-only 0.2246). The neural target for stage 3 is a 7078-parameter TCN (test combined 0.0234). Results are in [results/stage2_results.csv](results/stage2_results.csv) and the design notes in [docs/design/stage2.md](docs/design/stage2.md).

## Stage 3

Stage 3 quantizes `tcn_w253_seed0` with symmetric integer-only inference. Run it with:

```bash
python -m pipeline.stage3 --data-dir data
```

Post-training int8 combined F0.5 is 0.1321. int4 activations drop that score. C headers for stage 4 are in [quantization/headers/](quantization/headers/). Design notes are in [docs/design/stage3.md](docs/design/stage3.md).

## Stage 4

Stage 4 compiles a static-allocation C kernel for the Stage 3 integer TCN and runs it on QEMU RISC-V (`virt`, RV32IM). When Renode is installed with the `riscv_virt` platform, the same image is also checked on Renode. Run it with:

```bash
python -m pipeline.stage4 --data-dir data
```

The command checks the stage 1 gate, compares QEMU int8 heads with `quantization/integer.py`, and scores the QEMU alarms with unmodified `ESAScores`. Design notes are in [docs/design/stage4.md](docs/design/stage4.md). Results are in [results/stage4_results.csv](results/stage4_results.csv).

## Stage 5

Stage 5 re-scores the Stage 1 gate, checks that the committed stage tables still agree, writes [results/final_summary.csv](results/final_summary.csv), and writes a format-checked score file for the Stage 2 selected detector. It does not upload that file. Run it with:

```bash
python -m pipeline.stage5 --data-dir data --no-download
```

Design notes are in [docs/design/stage5.md](docs/design/stage5.md).

## Measured test scores

Unmodified `ESAScores`, Mission 1 lightweight test split. Combined is the headline mode.

| Detector | Combined F0.5 | Anomalies-only F0.5 | Rare hits |
| --- | ---: | ---: | ---: |
| Global STD5 | 0.25268680372486935 | 0.21136388870820877 | 4/36 |
| trailing IQR | 0.5437977117460051 | 0.22461676276390555 | 17/36 |
| Telemanom-ESA | 0.08185802571735683 | 0.013808248994046422 | 27/36 |
| Chronos-2-small | 0.040161155528262237 | 0.00851939840183502 | 31/36 |
| fp32 TCN `tcn_w253_seed0` | 0.023397074243605164 | 0.003681925329386188 | 22/36 |
| int8 PTQ TCN | 0.13213662427737718 | 0.0628360107766549 | 6/36 |
| int4 weights, int8 activations | 0.12400787828895933 | 0.1237758224554186 | 1/36 |
| QEMU RV32IM int8 TCN | 0.13213662427737718 | 0.0628360107766549 | 6/36 |
| Renode parity | 0 of 600000 int8 head mismatches on five 20000-row slices | | |

The QEMU int8 scores match the Stage 3 int8 PTQ figures. Trailing IQR remains the walk-forward selection. The quantized TCN is the integer kernel that was placed on the emulated CPU.

## Footprint and projected latency

Stage 3 weight bytes: 28312 fp32, 7384 int8, 3896 packed int4. Analytic streaming peak RAM for the TCN buffers is 9684 bytes.

Stage 4 firmware, after the `PHDRS` split:

| Quantity | Bytes |
| --- | ---: |
| TCN state `g_tcn` | 27392 |
| TCN-only static RAM (combined `.bss` minus IQR symbols) | 27392 |
| IQR windows and bookkeeping | 1128996 |
| Combined TCN+IQR `.data + .bss` | 1156388 |

The 16 MiB linker window also holds the stack. That stack is not in the 1156388 figure.

On the Stage 4 QEMU re-run after the linker `PHDRS` split, cycles per sample were 70460.46766454454. Projected latency is 0.001409209353290891 s at 50 MHz and 0.0007046046766454455 s at 100 MHz, against a 30-second telemetry cadence. Those counters track retired instructions on QEMU virt. They are not a cycle-accurate LEON measurement. The first Stage 4 merge recorded 69557.17040148906 cycles per sample on the same image family; the counter moves between runs.

## Reproduction

From the repository root, after Mission 1 is under `data/`:

```bash
python -m pipeline.stage1 --data-dir data --no-download
python -m pipeline.stage2 --data-dir data --no-download
python -m pipeline.stage3 --data-dir data --no-download
python -m pipeline.stage4 --data-dir data --no-download
python -m pipeline.stage5 --data-dir data --no-download
python -m pytest -q
```

Stage 4 and Stage 5 need `riscv64-unknown-elf-gcc` and `qemu-system-riscv32`. Renode 1.17.1 with `platforms/cpus/riscv_virt.repl` is used when that install is present.
