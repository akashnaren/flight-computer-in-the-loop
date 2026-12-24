# Flight Computer in the Loop

Shrinking a spacecraft telemetry anomaly detector to run on an emulated flight computer.

## How it works

The project takes an anomaly detector for spacecraft telemetry and reduces it to fit the limits of a flight computer. The reduced model is meant to run on an emulated target, so its behavior can be checked in the loop before any flight hardware is involved.

The repository currently contains the license, this README, the stage 1 evaluation pipeline, the stage 2 causal detectors, the stage 3 integer quantization of the TCN, and the stage 4 RISC-V emulation of that integer kernel.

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

Stage 4 compiles a static-allocation C kernel for the Stage 3 integer TCN and runs it on QEMU RISC-V (`virt`, RV32IM). When Renode is installed with the `riscv_virt` platform, the same image is also checked on Renode. RISC-V is a flight-class stand-in; ESA heritage is SPARC LEON. Run it with:

```bash
python -m pipeline.stage4 --data-dir data
```

The command checks the stage 1 gate, compares QEMU int8 heads with `quantization/integer.py`, and scores the QEMU alarms with unmodified `ESAScores`. Design notes are in [docs/design/stage4.md](docs/design/stage4.md). Results are in [results/stage4_results.csv](results/stage4_results.csv).
