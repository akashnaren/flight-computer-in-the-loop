# Flight Computer in the Loop

Shrinking a spacecraft telemetry anomaly detector to run on an emulated flight computer.

## How it works

The project takes an anomaly detector for spacecraft telemetry and reduces it to fit the limits of a flight computer. The reduced model is meant to run on an emulated target, so its behavior can be checked in the loop before any flight hardware is involved.

The repository currently contains the license, this README, and the stage 1 evaluation pipeline. No detector has been shrunk or emulated yet.

## Stage 1

Stage 1 loads ESA-ADB v2 Mission 1, resamples it the way the benchmark does, and scores the Global STD baseline with the official ESA scorer. Run it with:

```bash
python -m pipeline.stage1 --data-dir data
```

Gate: Global STD5, combined mode, scores 0.2527 against the published 0.253. Design notes are in [docs/design/stage1.md](docs/design/stage1.md).

## Planned tooling

| Area | Plan |
|---|---|
| Dataset | [ESA-ADB v2](https://zenodo.org/records/15237121) (Zenodo 15237121), in use for stage 1 |
| Emulation | QEMU and Renode, targeting RISC-V |

Emulation is not implemented yet.
