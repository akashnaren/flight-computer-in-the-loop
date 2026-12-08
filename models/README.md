# Models

Stage 1 baselines live here: threshold alarms and an isolation forest. Stage 2 adds a small forecaster (1D-CNN, TCN, or GRU). Detection for the forecaster is forecast error above a threshold.

Telecommands are added as inputs after a telemetry-only forecaster works. A zero-shot foundation-model baseline, for example Chronos-2, belongs here too.
