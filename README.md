# Flight Computer in the Loop

This project tests whether a small anomaly detector, trained on real spacecraft telemetry, can be quantized and run on an emulated flight-class CPU.

The detector is quantized with our own scheme, first to int8 and then to int4. Inference is compiled C, running on the emulator, with instruction and cycle counts measured. It also has to stay quiet during commanded changes. Those changes are rare, but they are nominal operations, not failures.

## Headline claim

The claim this work is built to test, once there are measurements:

> A quantized detector within X% of a foundation model, at Y instructions per sample on an emulated flight CPU, with false alarms on rare nominal events measured.

X and Y are placeholders. They are not results.

Whether giving the model telecommands reduces false alarms on those commanded changes is a question to test. The outcome gets reported either way.

## Status

Scaffolding only. No model has been trained, and this repository has no scores, no false-alarm counts, and no instruction or cycle measurements.

## Data

The dataset is the ESA Anomaly Dataset (ESA-ADB): real telemetry from three ESA missions. Channels are anonymized.

- Download: https://zenodo.org/records/12528696
- Concept DOI: https://zenodo.org/records/12528695
- Paper: [European Space Agency Benchmark for Anomaly Detection in Satellite Telemetry](https://arxiv.org/abs/2406.17826)
- Benchmark code (MIT): https://github.com/kplabs-pl/ESA-ADB

Mission 1 and Mission 2 are the two benchmark missions. Together they have 176 channels, 821 telecommands, and 844 annotated events, of which 148 are anomalies. Mission 3 is not part of the benchmark. All three missions together have 224 channels, 1,430 annotated events, and 156 anomalies. The Zenodo record is about 11.6 GB compressed.

ESA-ADB is licensed CC BY 3.0 IGO. Credit ESA when you use it. Download it separately into `data/`. That directory is listed in `.gitignore`, and the dataset files must not be committed.

For a quicker start, the smaller OPSSAT-AD set is at https://zenodo.org/records/12588359. Download it separately as well, and do not commit it. It keeps its own license.

## Plan

Each stage can ship on its own.

### 1. Data pipeline and baselines

Build the data pipeline and simple baselines: threshold alarms and an isolation forest. Score them with the ESA event-wise F0.5 and the corrected event-wise F0.5. Start on Mission 1.

### 2. Small forecaster

Train a small forecaster (a 1D-CNN, a TCN, or a GRU). Detection is forecast error above a threshold. After a telemetry-only model works, add telecommands as inputs. Include a zero-shot foundation-model baseline, for example Chronos-2.

### 3. Our own quantization

Post-training int8 first, then quantization-aware training and int4.

### 4. Emulator

Run the C inference as a periodic task on an emulated flight-class CPU, and measure instructions and cycles against a deadline.

The default stand-in is RISC-V (RV32IM) via QEMU or Renode. Most ESA flight computers have historically used SPARC LEON processors, and RISC-V is an emerging option, so this target is a flight-class stand-in. An emulator of our own is optional later.

### 5. Stretch

Bit-flip fault injection, a dashboard, and distillation. Sparse-autoencoder interpretability is not planned.

## Layout

- `pipeline/` — load and prepare ESA-ADB, starting with Mission 1.
- `models/` — baselines, the small forecaster, telecommand inputs, and the foundation-model baseline.
- `quantization/` — post-training int8, then quantization-aware training and int4.
- `emulator/` — C inference as a periodic task, with instruction and cycle counts.
- `eval/` — event-wise F0.5, false alarms on rare nominal events, and the cost measurements.
- `data/` — local dataset download. Gitignored. Never commit it.

## License

Code in this repository is MIT. See [LICENSE](LICENSE).

ESA-ADB remains under CC BY 3.0 IGO. Credit ESA. OPSSAT-AD and any other dataset keep the license on their own record. The ESA-ADB benchmark code is MIT and lives in its own repository.
