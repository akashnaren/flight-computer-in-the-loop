# Stage 3 design record

This note is the design record for integer-only quantization of the stage 2 neural target `tcn_w253_seed0`. Each section says what was built, the choice that was made, the alternatives that were rejected, and any deviation. The measured table is at the end. The numbers were not adjusted to look better.

The scheme is standard symmetric integer quantization with integer-only inference: int8 (or int4) kernels, int32 accumulators, and gemmlowp/TFLite requantization. It is not a novel quantizer.

## Target and training recipe

**Built.** Stage 3 loads or trains the same final `tcn_w253_seed0` checkpoint as stage 2: window 253, hidden 16, kernel 5, dilations `(1, 2, 4, 8, 16, 32)`, 7078 parameters, seed 0. The command is `python -m pipeline.stage3 --data-dir data`.

**Choice.** Keep the stage 2 training recipe. Adam, learning rate `1e-3`, batch 512, 2048 steps per epoch, cap 40, patience 4. The deployment fit uses every training row before the last walk-forward block and early-stops on that last block. This run restored the stage 2 checkpoint behaviour: 19 epochs, validation MSE `0.12308315932750702`. The float test score reproduced exactly: combined `0.023397074243605164`, anomalies-only `0.003681925329386188`, rare hits 22/36.

The error rule stays the stage 2 walk-forward choice for this seed: static quantile 0.9995, `k = 3`, extend 10. Numeric levels are refit on nominal pre-test errors of each variant, matching stage 2's final threshold refit. The test labels are not in that fit.

**Alternatives.** Retraining a different architecture was rejected. Changing the threshold grid after seeing quantized scores was rejected. Using seed 1 because its float test score is higher was rejected; stage 2 chose seed 0 on walk-forward mean.

**Deviation.** None on the float recipe. Quantization-aware training, when it runs, uses the same optimizer budget and starts from the float weights.

## Scale and zero-point math

**Built.** `quantization/params.py`. Symmetric quantization, zero-point 0.

For a tensor with peak absolute value `m` and representable maximum `qmax`:

- `scale = m / qmax` when `m > 0`, otherwise `scale = 1`
- `q = clip(round(x / scale), -qmax, qmax)`
- `x ≈ q * scale`

int8 uses `qmax = 127`. int4 uses `qmax = 7`. Signed int4 codes are stored in int8 arrays and packed two per byte for the C header, low nibble first.

Weights are per output channel. Activations and the network input are per tensor. Bias channel `c` is int32 at scale `input_scale * weight_scale[c]`.

The real requantization multiplier is `input_scale * weight_scale[c] / output_scale`. It is stored as a Q31 significand and a signed shift by `frexp`, matching TFLite `QuantizeMultiplier`. The integer kernel applies `SaturatingRoundingDoublingHighMul` and `RoundingDivideByPOT`. There is no float divide in that hot path.

**Calibration.** Peaks are collected on nominal training rows only: every channel label 0, a full past window, and the row inside the deployment fit mask (training rows before the last walk-forward block). At most 20000 such windows are drawn with seed 0. The test split is not read. Annotated training rows are not in the peak.

This run used 20000 calibration windows. Input scale `1.2892868354849711`. Head scale `0.029966266136469803`.

**Alternatives.** Asymmetric quantization with a nonzero zero-point was rejected; the assignment asks for symmetric. Per-tensor weights were rejected because per-channel is the usual conv choice and fits the same integer kernel. Calibrating on the test split was rejected. A learned scale was rejected as a novel scheme.

## Integer inference and Stage 4 headers

**Built.** `quantization/integer.py` is a NumPy integer-only forward. Causal dilated convs accumulate int8×int8 products into int32, add the int32 bias, requantize, then ReLU by clamping at 0. The linear head is the same without ReLU. Dequantization of the six outputs happens after that graph, when the forecast is compared with the original-unit sample.

`quantization/fakequant.py` rounds to the same grids and then uses float arithmetic. Alarm parity is integer alarms versus fake-quant alarms on the joined train+test series, after the same threshold and post-processing.

C headers written by this run:

- `quantization/headers/tcn_int8.h` — int8 weights, int32 bias, multipliers, shifts, scales, norm stats, error thresholds, `k` and extend
- `quantization/headers/tcn_int4.h` — packed int4 weights, int8 activations
- `quantization/headers/trailing_iqr.h` — window 20160, alpha = beta = 6 stored as 6000/1000, `k = 1`, extend 2, values scaled by 1e6 into int32

**Choice.** The deployed integer graph is the scored quantized detector. Fake-quant is the PyTorch mirror used for parity, not a second scorer.

**Deviation.** Integer versus fake-quant alarms differed on 390 of 44184966 channel-samples. That is the measured residual between integer requantization and float fake-quant rounding. The reported F0.5 numbers are the integer path.

The sequence forward is used on the long series. For this network the receptive field equals the window, so the causal output at `t-1` matches a window `values[t-253:t]`. A unit test checks that contract on a short series.

## Progression

**Built.** float → post-training int8 → QAT only if PTQ combined F0.5 drops versus the measured float model → int4 weights with int8 activations → int4 weights and int4 activations.

**Choice.** QAT uses frozen PTQ activation scales, fake-quant of the live weights, and a straight-through estimator. This run's int8 PTQ combined score rose from `0.023397074243605164` to `0.13213662427737718`, so QAT was not run. The rise is reported as measured. Rare-nominal hits fell from 22/36 to 6/36, which raises combined precision.

int4 weights with int8 activations stayed near the int8 score. int4 activations dropped combined F0.5 to `0.0008401402687441602`. That variant is reported and is not the Stage 4 default.

**Alternatives.** Running QAT after a score increase was rejected; the progression says QAT if PTQ drops. Dropping the int4-activation measurement because it scored poorly was rejected.

## Footprint

7078 parameters.

| Representation | Weight bytes |
| --- | ---: |
| fp32 parameters | 28312 |
| int8 codes plus int32 biases | 7384 |
| packed int4 codes plus int32 biases | 3896 |

Peak RAM estimate for a streaming C kernel: input window 1518 bytes, two int8 activation buffers 8096 bytes, one int32 accumulator row 64 bytes, head 6 bytes, total 9684 bytes. Scales live with the weights.

Max absolute one-step error on the test split versus fp32, from the stage 3 command: int8 PTQ `0.7920846030099223`, int4 weights `0.7920846030099223`, int4 weights and activations `0.7920846030099223`. The identical peak is a single worst sample, not evidence that the three graphs are the same: their F0.5 scores differ.

## What the run measured

Command, from the repository root:

```bash
python -m pipeline.stage3 --data-dir data --no-download
```

Global STD5 combined was exactly `0.25268680372486935` (`GATE_OK True`). Unmodified `ESAScores`, both modes. Rare hits out of 36.

| Variant | Combined F0.5 | Anomalies-only F0.5 | Rare hits | X combined | X anomalies |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 `tcn_w253_seed0` | 0.023397074243605164 | 0.003681925329386188 | 22/36 | 0 | 0 |
| int8 PTQ | 0.13213662427737718 | 0.0628360107766549 | 6/36 | -0.10873955003377202 | -0.05915408544726872 |
| int8 QAT | not run | not run | | | |
| int4 weights, int8 activations | 0.12400787828895933 | 0.1237758224554186 | 1/36 | -0.10061080404535416 | -0.12009389712603241 |
| int4 weights and activations | 0.0008401402687441602 | 0.00019403533335890115 | 20/36 | 0.022556933974861004 | 0.003487889996027287 |

X is the drop from the stage 2 fp32 figures. A negative X is an increase.

Float model gap (reference minus float combined / anomalies):

| Reference | Combined | Anomalies-only | Rare hits | Gap combined | Gap anomalies |
| --- | ---: | ---: | ---: | ---: | ---: |
| trailing_iqr | 0.5437977117460051 | 0.22461676276390555 | 17/36 | 0.5204006375024 | 0.22093483743451936 |
| Global STD5 | 0.25268680372486935 | 0.21136388870820877 | 4/36 | 0.2292897294812642 | 0.20768196337882258 |
| Telemanom-ESA | 0.08185802571735683 | 0.013808248994046422 | 27/36 | 0.05846095147375166 | 0.010126323664660234 |
| Chronos-2-small | 0.040161155528262237 | 0.00851939840183502 | 31/36 | 0.016764081284657072 | 0.004837473072448832 |

The literal table is `results/stage3_results.csv`.

## Known limits

- QAT was not run because int8 PTQ did not drop combined F0.5.
- Integer and fake-quant alarms are close, not identical: 390 channel-sample mismatches.
- int4 activations are feasible and were scored; they are not the Stage 4 default.
- Peak RAM is an analytic buffer count, not a QEMU measurement. Stage 4 measures cycles.
- The trailing IQR header stores integer-friendly parameters. It does not replace the compiled rolling-quantile helper used in stage 2 scoring.
- Dequantization of the six forecasts, and the original-unit error, sit after the integer hot path.
