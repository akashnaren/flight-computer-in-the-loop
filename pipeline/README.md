# Pipeline

`python -m pipeline.stage1` loads ESA-ADB Mission 1, resamples the lightweight channels onto the 30-second grid, and writes the baseline score table.

`python -m pipeline.stage2` reuses that cache, checks the Global STD5 gate, and writes the stage 2 detector table. Thresholds are chosen on walk-forward blocks inside the training period.

`python -m pipeline.stage3` loads the stage 2 neural target, quantizes it, and writes the stage 3 score table.

`python -m pipeline.stage4` builds the RISC-V firmware, runs the integer TCN in QEMU, checks bit-exact parity with the Stage 3 integer kernel, and writes the stage 4 score table.

`python -m pipeline.stage5` checks the stage 1 gate, audits the committed stage tables, writes `results/final_summary.csv`, and writes a format-checked score file. It does not upload that file.

Put downloads in `data/` at the repository root. That directory is gitignored.
