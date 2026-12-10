# Pipeline

`python -m pipeline.stage1` loads ESA-ADB Mission 1, resamples the lightweight channels onto the 30-second grid, and writes the baseline score table.

`python -m pipeline.stage2` reuses that cache, checks the Global STD5 gate, and writes the stage 2 detector table. Thresholds are chosen on walk-forward blocks inside the training period.

Put downloads in `data/` at the repository root. That directory is gitignored.
