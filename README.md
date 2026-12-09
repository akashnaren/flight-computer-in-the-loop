# Flight Computer in the Loop

Shrinking a spacecraft telemetry anomaly detector to run on an emulated flight computer.

## Overview

This project takes an anomaly detector for spacecraft telemetry and reduces it to fit the limits of a flight computer. The reduced model is meant to run on an emulated target, so its behavior can be checked in the loop before any flight hardware is involved.

The repository currently contains only the license and this README. No code, results or pipeline stages have been added yet.

## Planned work

| Area | Plan |
| --- | --- |
| Dataset | [ESA-ADB v2](https://zenodo.org/records/15237121) (Zenodo 15237121) |
| Emulation | QEMU and Renode, targeting RISC-V |

These items are planned and not yet implemented.

## License

Released under the [MIT License](LICENSE).
