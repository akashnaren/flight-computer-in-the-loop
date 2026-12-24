# Stage 5 design record

This note is the design record for the final audit of Stages 1–4. Each section says what was built, the choice that was made, the alternatives that were rejected, and any deviation. The measured numbers come from `python -m pipeline.stage5 --data-dir data --no-download` and from the Stage 4 re-run after the linker change. They were not adjusted.

Stage 5 printed `GATE_OK True`, `TABLES_OK True`, `SUBMISSION_OK True`, and `PHDRS_OK True`. The score file is `data/derived/mission1_lightweight_kaggle_submission.csv`: 7364161 rows, 6 channels, 132378 alarms, SHA256 `b7d6dd7cb30ae62c88592e1804e9099c6a225942f14b020ebbbe24240ce97d8e`. Trailing IQR combined F0.5 on that file is `0.5437977117460051`.

RISC-V remains a stand-in. ESA flight heritage is SPARC LEON. This stage does not claim a LEON port, a flight-hardware run, or a Kaggle upload.

## Final architecture

**Built.** Five commands, each checking the Stage 1 Global STD5 combined gate `0.25268680372486935` before later work:

1. Stage 1 loads ESA-ADB v2 Mission 1, resamples the lightweight channels 41–46 onto the 30-second grid, and scores Global STD with unmodified `ESAScores`.
2. Stage 2 searches causal detectors on walk-forward blocks inside training and scores each frozen candidate once on the test split. Trailing IQR is the selected detector. `tcn_w253_seed0` is the neural target.
3. Stage 3 quantizes that TCN with symmetric integer-only inference and writes C headers.
4. Stage 4 compiles a static-allocation RV32IM image of the integer TCN and trailing IQR, runs the TCN on QEMU virt, and checks Renode virt when that install is present.
5. Stage 5 audits the committed tables, re-scores the gate, writes `results/final_summary.csv`, and writes a format-checked score file.

The in-the-loop detector is the int8 TCN. The walk-forward winner on this split is trailing IQR. Those are different roles, and the tables keep both.

**Choice.** Stage 5 reads the committed CSVs and re-computes only the gate and the selected detector's test alarms. Re-running Stage 2 training, Stage 3 calibration, and the full Stage 4 QEMU series inside Stage 5 would hide a table mismatch behind a second long measurement. The assignment still re-runs Stage 1 and Stage 4 as separate verification commands.

**Alternatives.** Replacing the committed tables with a fresh Stage 5 score of every detector was rejected; the earlier stages already wrote those numbers. Changing `ESAScores` was rejected.

**Deviation.** Stage 5 does not re-run Renode. The Stage 4 re-run after the linker change did: `RENODE_HEAD_MISMATCH 0 of 600000`. QEMU int8 heads matched on the joined series, `HEAD_MISMATCH 0 of 88369932`.

## Trade-offs

### Trailing IQR versus the quantized TCN

Trailing IQR scored test combined `0.5437977117460051` and anomalies-only `0.22461676276390555`, with 17 of 36 rare-nominal hits. The fp32 TCN scored `0.023397074243605164` combined. int8 PTQ raised that combined score to `0.13213662427737718` while rare hits fell from 22/36 to 6/36. QEMU reproduced the int8 figures.

IQR wins the walk-forward rule and the test combined score. The TCN is the network that was quantized and run on the emulated CPU. Stage 5 does not rewrite the Stage 2 selection after seeing those test scores.

The firmware image holds both kernels. Combined static RAM is 1156388 bytes, almost all of it the IQR windows. TCN-only static RAM is 27392 bytes. A flight image that shipped only the integer TCN would keep the smaller figure. This repository's Stage 4 image keeps both, because Stage 4 host-checked the IQR kernel as well.

### RISC-V stand-in versus SPARC LEON heritage

The assignment asks for RISC-V first and names SPARC LEON as ESA heritage. Stage 4 built RV32IM + Zicsr, with no FPU. Input scaling uses software `double`. The convolution hot path is integer. A LEON port would change the ISA, the boot path, and the cycle model. It was left for later work.

### QEMU versus Renode versus flight hardware

QEMU 8.2.2 `virt` is the required in-the-loop target. The full joined Mission 1 series ran there. Renode 1.17.1 `riscv_virt` ran the same ELF on five 20000-row slices. Neither machine is a radiation-hardened flight computer. The Stage 5 re-run measured 70460.46766454454 cycles/sample and 70468.13337283093 instructions/sample. Projected latency is 0.001409209353290891 s at 50 MHz and 0.0007046046766454455 s at 100 MHz. Latency at those clocks is a projection from those counters against the 30-second cadence.

## Stage 4 polish

**Linker `PHDRS`.** The Stage 4 ELF used one `LOAD` segment with RWX permissions, and GNU ld warned about it. `emulator/linker.ld` now declares an RX text segment and an RW data segment. After the change, `readelf -l` reports `R E` and `RW`. The firmware window is still `0x80000000`–`0x81000000`, and the bulk sample blob is still at `0x82000000`.

**RAM report.** Stage 4 previously printed one `static_ram` figure, `.data + .bss`. It now also prints TCN state, IQR state, TCN-only static RAM, and combined static RAM, so a reviewer can see both numbers.

## Score-file artifact

**Built.** Stage 5 writes `data/derived/mission1_lightweight_kaggle_submission.csv` from the Stage 2 selected detector, trailing IQR. The file follows this repository's ESA-ADB score contract in `eval/contract.py`: headerless, one row per test timestamp, one 0/1 column per lightweight channel, channels in `channel_41` … `channel_46` order. Stage 5 checks exact row count 7364161, that channel order, the headerless schema, 0/1 values, a non-trivial alarm count, and SHA256. It then re-scores those alarms and requires the Stage 2 combined F0.5.

**Choice.** Use the selected detector. That is the detector Stage 2 would ship on score. The public Kaggle ESA-ADB challenge used a different file: a header `id,is_anomaly` and one bit per timestamp on a hidden test set whose ids started at 14728321. This repository scores the v2 Mission 1 lightweight test of 7364161 rows. The artifact is the benchmark score file, not a Kaggle upload of that hidden-test format.

**Alternatives.** Uploading to Kaggle was rejected; a submission needs the owner's go-ahead. Writing the int8 QEMU alarms as the artifact was rejected because Stage 2 selected trailing IQR. Adding a header was rejected because `eval/contract.py` and the ESA-ADB runner expect a headerless file.

**Deviation.** The file is gitignored with the rest of `data/`. The SHA256 and alarm count are printed by Stage 5 and recorded in `results/final_summary.csv`.

## Kaggle submission readiness

The artifact is format-checked and not submitted.

Checklist, awaiting owner OK:

- Stage 1 gate is exactly `0.25268680372486935`.
- Score file is headerless, 7364161 rows, 6 columns, values in `{0, 1}`.
- Channel order is `channel_41` through `channel_46`.
- Alarm count is neither 0 nor every cell.
- SHA256 is recorded.
- No Kaggle login, upload, or submission was made.
- The public challenge file format (`id,is_anomaly`) is a different contract from this repository's score file. Mapping one onto the other, and any hidden-test ids, wait for the owner.

## ESA-ADB upstream findings

These notes are drafts only. No upstream pull request was opened.

- CPython 3.12 `zipfile` rejects compression method 9. The v2 Mission 1 archive uses that Deflate64 method on `channels.csv`. Stage 2 falls back to the system `unzip`. Upstream could document that, or recompress the member.
- The published Telemanom-ESA reconstruction files have 521280 rows. This repository's v2 lightweight test has 7364161 rows. Those files were not passed to `ESAScores`.
- Pruned Telemanom-ESA uses a window that looks ahead. Stage 2 left it `not_run` under the causal rule.
- The copied affiliation sources emit `SyntaxWarning` for invalid escape sequences on Python 3.12. This repository did not edit those files.

## Known limits

- Stage 5 does not re-train Stage 2 or re-quantize Stage 3.
- Renode parity in the summary is the Stage 4 record, plus the live Stage 4 re-run after the linker change.
- The score-file artifact is trailing IQR, not the QEMU int8 TCN.
- QEMU and Renode virt are not SPARC LEON and not flight hardware.
- The public Kaggle challenge is closed to new competitive ranking as a 2025 contest; this stage still prepares a local artifact and does not submit it.
