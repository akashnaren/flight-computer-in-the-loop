# Flight Computer in the Loop

Three numbers decide whether a small anomaly detector can ride along on a spacecraft:

1. **Compression.** How many points of corrected event-wise F0.5 the int8 and int4 copies lose against the float copy of the same model.
2. **Accuracy.** How that float model compares with the best published lightweight baseline (pruned Telemanom-ESA, 0.786 on Mission 1) and with Chronos-2.
3. **On-board cost.** Instructions per sample and kilobytes of memory on an emulated RISC-V flight-class stand-in. False alarms on rare nominal events are counted on their own, apart from real anomalies.

Integer quantization is a standard tool. The measurement is the combination: a causal detector, the accuracy it keeps after it is shrunk, and what it costs to run on a flight-class CPU.

Stage 1 builds the check that later models have to pass. It loads Mission 1 of the ESA Anomaly Dataset, version 2, resamples it the way the benchmark does, and scores Global STD with the official ESAScores metric. The gate is Global STD5 = 0.253 corrected event-wise F0.5 on the Mission 1 lightweight channels, anomalies and rare nominal events together.

`python -m pipeline.stage1 --data-dir data` measured **0.25268680372486935**. That is the published 0.253 at the three decimals the paper prints. Corrected precision was 0.2882207712415076 (published 0.288) and corrected recall was 0.16923076923076924 (published 0.169). The scorer and the target were not adjusted. The table is [results/stage1_baselines.csv](results/stage1_baselines.csv).

## The problem

Operators watch hundreds of telemetry channels. A few of them are genuine anomalies. Many more are rare events that are unusual and still nominal: a commanded change, a planned manoeuvre, a mode switch. An alarm on those events wastes the operator's time, so the benchmark scores them together with anomalies and, separately, we count how many of them were alarmed.

The data are real ESA mission telemetry, anonymized. Names, times, and values are rescaled, so a "30 second" sample is anonymized time, not flight time. Mission 1 is the first benchmark mission. The lightweight subset is channels 41–46, one subsystem with a low signal-to-noise ratio. That subset is where the published lightweight numbers come from.

## How this stage works

Raw channel files are zip-compressed pickled tables. Each table has a timestamp index and one value column, sampled irregularly. The pipeline carries the last value forward onto one 30-second grid, splits the series at 2007-01-01 (that timestamp stays in training; the test set starts on the next step), and keeps 2006-10-01 through the split as the validation tail. Global STD does not tune anything on validation or on the test set. It estimates each channel's mean and standard deviation from nominal training samples and raises an alarm when a new sample is more than 5 standard deviations away (STD5) or 3 (STD3). The decision uses the current sample only.

Scores are written with no header, one row per test timestamp, and one 0/1 column per channel. The benchmark's global alarm is the maximum across those columns. ESAScores then reports the corrected event-wise F0.5, which is the benchmark's main number. Two modes are always reported: combined (anomalies and rare nominal events, the benchmark default) and anomalies only. A third count says how many rare nominal events in the test set contained at least one alarm.

## Results

Published Mission 1 lightweight corrected event-wise F0.5, from the DMLR paper (phase 5, the 84-month training set), next to the number this repository computed. Stage 2 detectors are causal: an alarm at time t uses only samples up to t. The Kaggle winning entries used centered windows, which this repository does not. Their official final score (first place 0.865) is on a hidden test set and is context only.

| Detector | Mode | Published | This run |
| --- | --- | ---: | ---: |
| Global STD5 | combined | 0.253 | 0.2526868037 |
| Global STD5 | anomalies only | 0.211 | 0.2113638887 |
| Global STD3 | combined | 0.001 | 0.0010811798 |
| Global STD3 | anomalies only | <0.001 | 0.0003478250 |
| Telemanom-ESA | combined | 0.178 | 0.0818580257 |
| Telemanom-ESA | anomalies only | 0.090 | 0.0138082490 |
| Pruned Telemanom-ESA | combined | 0.786 | not run |
| Pruned Telemanom-ESA | anomalies only | 0.968 | not run |
| Trailing IQR (selected) | combined | — | 0.5437977117 |
| Trailing IQR (selected) | anomalies only | — | 0.2246167628 |
| TCN window 253, seed 0 (neural target) | combined | — | 0.0233970742 |
| TCN window 253, seed 0 (neural target) | anomalies only | — | 0.0036819253 |

The lightweight test set, after the benchmark's fully-inside time filter and the channel filter, has 29 anomalies and 36 rare nominal events. Global STD5 raised an alarm inside 4 of those 36. The selected stage 2 detector is a trailing IQR on the sum of channels 41–46 (window 20160, multiplier 6). It was chosen by a walk-forward mean inside the training year before 2007-01-01, not by the test set. That mean is 0.5158693034304832. On the test set it scores 0.5437977117460051 combined and 0.22461676276390555 anomalies-only, with an alarm inside 17 of 36 rare nominal events.

The neural model for the next stage is the long causal TCN, seed 0, 7078 parameters, window 253. Its walk-forward combined score is 0.23908347757130208, the best of the neural pool. Three seeds of that network have test combined mean 0.08343506260627677 and sample standard deviation 0.07460672591436934. Seed 1's test score is higher than seed 0's and was not used to pick the target. Pruned Telemanom-ESA was not run, because its published threshold looks ahead. Chronos-2-small was timed and then scored as an offline reference. The full table is in [results/stage2_results.csv](results/stage2_results.csv). The design record, including what this revision changed, is [docs/design/stage2.md](docs/design/stage2.md).

```bash
python -m pipeline.stage2 --data-dir data
```

That command reuses the stage 1 cache and checks that Global STD5 combined is still exactly 0.25268680372486935.

Scorer checks on a synthetic series, using unmodified ESAScores: an all-ones prediction scores 0.0, and an exact copy of the ground-truth intervals scores 1.0. An all-zero prediction does not return 0. `ESAScores.score` raises `ValueError: zero-size array to reduction operation maximum which has no identity` inside its affiliation block. That exception is recorded in [results/stage1_sanity.csv](results/stage1_sanity.csv). The scorer was not patched.

Isolation forest is not fitted.

## Run it

```bash
pip install -r requirements.txt
python -m pipeline.stage1 --data-dir data
```

That command downloads Mission 1 from Zenodo record [15237121](https://zenodo.org/records/15237121) if the files are not already under `data/`, checks the zip against the record's MD5, resamples the lightweight channels, writes the STD5 score file under `data/derived/`, and prints the score table. `data/` is gitignored. Dataset files are never committed.

Tests, which do not need the dataset:

```bash
python -m pytest
```

## Data

The dataset is the ESA Anomaly Dataset (ESA-ADB), version 2.

- Download: https://zenodo.org/records/15237121
- Concept DOI: https://zenodo.org/records/12528695
- Paper: [European Space Agency Dataset and Benchmark for Real-World Anomaly Detection in Spacecraft Time Series](https://data.mlr.press/assets/pdf/v03-23.pdf) (DMLR, 2026). The preprint is [arXiv:2406.17826](https://arxiv.org/abs/2406.17826).
- Benchmark code (MIT): https://github.com/kplabs-pl/ESA-ADB

All three missions together have 224 channels and 157 anomalies: Mission 1 has 118, Mission 2 has 31, Mission 3 has 8. The figure 156 is Mission 3's count of invalid segments, not the anomaly count. Mission 1 and Mission 2 are the benchmark missions. Mission 3 is excluded by the benchmark authors. The Zenodo record is about 11.6 GB compressed.

ESA-ADB is licensed CC BY 3.0 IGO. Credit ESA when you use it.

The official scorer is copied, unmodified, into `eval/official_esa/` from the ESA-ADB repository (MIT). See [docs/design/stage1.md](docs/design/stage1.md) for the design record.

## What comes next

Later stages train a small causal forecaster, compare it with Chronos-2, shrink it to int8 and int4, and count instructions on a RISC-V stand-in (`qemu` with an instruction-count plugin). Most ESA flight computers have been SPARC LEON machines. RISC-V is an emerging option, so the emulator is a flight-class stand-in, not a claim about a specific onboard computer. Thresholds stay on the validation split. Nothing in the detector is allowed to read a future sample.

## Layout

- `pipeline/` loads Mission 1, resamples it, and runs the stage 1 and stage 2 commands.
- `models/` holds Global STD, the causal IQR, the small TCN, and Telemanom-ESA inference.
- `eval/` holds the official scorer, the output contract, and the score table.
- `quantization/` and `emulator/` are placeholders for later stages.
- `data/` is the local dataset download. Gitignored.
- `docs/design/stage1.md` and `docs/design/stage2.md` record the design choices.

## License

Code in this repository is MIT. See [LICENSE](LICENSE).

ESA-ADB remains under CC BY 3.0 IGO. Credit ESA. The copied ESA-ADB scoring code stays under its own MIT license in `eval/official_esa/LICENSE`. The affiliation metrics keep the MIT license in `eval/official_esa/affiliation_based_metrics_repo/LICENSE`.
