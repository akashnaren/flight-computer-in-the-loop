# Quantization

Stage 3. Symmetric integer-only quantization of `tcn_w253_seed0`: post-training int8, then QAT if PTQ drops, then int4.

```bash
python -m pipeline.stage3 --data-dir data
```

C headers for stage 4 are written under `quantization/headers/`. Design notes are in `docs/design/stage3.md`.
