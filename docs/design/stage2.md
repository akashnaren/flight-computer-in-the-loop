# Stage 2 design record

This note is the design record for the causal detectors on Mission 1 lightweight channels 41–46. Each section says what was built, the choice that was made, the alternatives that were rejected, the upstream source it follows, and any deviation. The measured table is at the end. The owner reviews these choices; the numbers were not adjusted to look better.

The sections from Causality through the first measured table record the first revision. The revision below replaces the selection split, the TCN budget, the error-threshold grid, and the Chronos decision. Where they disagree, the revision is the current procedure.

## Revision: walk-forward selection

**Why.** The first revision ranked detectors on one validation tail, 2006-10-01 through 2007-01-01, which holds 2 anomalies and 1 rare nominal event. The selected trailing IQR scored 0.714 there by hitting the rare event and missing both anomalies, so its anomalies-only score on that tail was 0. A three-event tail is not a ranking. This revision scores several blocks inside the training period and does not read the test set until every candidate is frozen.

**Validation scheme, fixed before this revision's test scores.** The block length is the benchmark validation tail, computed from the training index: 264961 rows. `BLOCK_COUNT` is 4, the last four non-overlapping blocks of that length ending at the test split (one year, each season once). Eight blocks would have been another full year of TCN fits; one year already contains more than one anomaly id. The same N is used for every detector. A block is legal only when a full earlier block remains as history. Each block's quartiles, error thresholds, and network weights are fit only on rows strictly before that block. Early stopping watches mean squared error on the history block immediately before the holdout. That history block is not in the gradient and is not the scored block. The aggregate is the unweighted mean of corrected event-wise F0.5 over blocks that contain at least one event of the mode being scored. A block with nothing to detect is reported and left out of the mean. The official test split is scored once per frozen candidate, after the choice, with unmodified `ESAScores`. Test scores are not a field on `Candidate`.

Blocks, from training labels only:

| Block start | Rows | Anomaly ids | Rare nominal ids |
| --- | ---: | ---: | ---: |
| 2005-12-28 | 264961 | 0 | 0 |
| 2006-03-30 | 264961 | 1 | 1 |
| 2006-06-30 | 264961 | 1 | 0 |
| 2006-10-01 | 264961 | 2 | 1 |

The 2005-12-28 block has no scored events, so it is left out of every mean.

**Search without recording a real score as 0.** The 8000-run skip is gone. During search, `pr_from_events` is patched out. Corrected event-wise F0.5 is computed before that call, and a unit test checks that the patched value matches a full `ESAScores` call. A spec is skipped only when an upper bound is strictly below the best exact score so far. The bound treats every predicted run that misses every annotated interval as a false positive and assumes recall 1. A spec that could still win is scored exactly. Every number in the results table is a later call with the patch removed. Fences and post-processing `(k, extend)` are searched together. The first revision picked post-processing only after the raw fence.

**Error fences, declared before this revision's test scores.** Static quantiles are 0.99, 0.995, 0.999, 0.9995, and 0.9999. Trailing error pairs add `(6, 6)`, `(10, 10)`, and `(15, 15)` to the previous pairs, including Verde's `(3, 4)`. Windows stay 2880, 20160, and 140000.

**IQR result.** Global winner: sum, alpha = beta = 3.5, `k = 1`, extend 2. Walk-forward combined 0.4292868128164759, anomalies-only 0. Per block combined: none, 0.8333262793365884, 0.0, 0.45453415911283945. Test combined 0.0049070210891423395, anomalies-only 0.0012975160324646814, rare hits 14/36.

Trailing winner: sum, alpha = beta = 6, window 20160, `k = 1`, extend 2. Walk-forward combined 0.5158693034304832, anomalies-only 0. Per block combined: none, 0.8333262793365884, 0.0 (no predicted events on the June anomaly), 0.714281630954861. The October block is the old tail: precision about 1, recall 1/3, anomalies-only 0. Test combined 0.5437977117460051, anomalies-only 0.22461676276390555, rare hits 17/36. Telecommand holds 0, 1, 5, and 20 did not beat that walk-forward score, so hold 0 stayed and there is no `iqr_tc_suppress` row. The test fit uses every training row. The walk-forward fits do not.

**TCN.** Two stacks, both hidden 16 and kernel 5. The short stack is window 64, dilations `(1, 2, 4)`, receptive field 29, 3190 parameters. A window of 250 on that stack would not see more than 29 samples, so the long stack is dilations `(1, 2, 4, 8, 16, 32)`, receptive field 253, window 253, 7078 parameters. With the 11 telecommand inputs the long stack has 7958 parameters. Seeds are 0, 1, and 2. Each epoch draws 2048 batches of 512 windows. The cap is 40 epochs and patience is 4 on validation MSE, with the best weights restored. A 20-epoch cap was tried first. The oldest short-network block was still setting a new best validation MSE at epoch 19 (0.144924, then 0.157366 on epoch 20). The cap was raised to 40 before any test score of this revision. That block then stopped at epoch 27 with best validation MSE 0.144351. Annotated anomalies stay in the fit rows. The deployment model, used for the one test score, is fit on all training rows before the last block and early-stopped on that last block. Its numeric threshold is refit on nominal pre-test errors. The walk-forward score comes from the per-block models, which have not seen their holdouts.

Seed 0 of both stacks was trained on every block. The long stack won that comparison, 0.23908347757130208 against 0.2301307408403448, so seeds 1 and 2 were trained only for the long stack. The short stack's other seeds were not trained. Priority ≥ 3 inputs on the long stack, seed 0, scored 0.1111082882293939 and did not beat the same architecture without them, so the other telecommand seeds were not trained.

Walk-forward combined for `tcn_w253` seeds 0, 1, 2: 0.23908347757130208, 0.1110777907281254, 0.12578275395507033. Mean 0.15864800741816595, sample standard deviation 0.07004611074102182. Anomalies-only is 0 for every seed. Per block, seed 0 combined: none, 0.4999390562475132, 0.0, 0.21731137646639298. Its threshold is a static quantile 0.9995, `k = 3`, extend 10. Test combined for the three seeds: 0.023397074243605164, 0.1669586688942769, 0.05994944468094825. Mean 0.08343506260627677, sample standard deviation 0.07460672591436934. Rare hits 22, 14, and 20 of 36. Seed 1's test score is higher than seed 0's. It was not used to choose the neural target. `choose_neural` uses the walk-forward mean only, so the stage 3 target is `tcn_w253_seed0` (7078 parameters). Its test alarms are `data/derived/mission1_lightweight_stage2_neural_scores.csv`. In the results table, `selected` 2 marks that row. `selected` 1 marks the overall winner.

**Overall winner.** `trailing_iqr`, walk-forward combined 0.5158693034304832, 0 parameters. Test alarms are `data/derived/mission1_lightweight_stage2_scores.csv`. Every on-board candidate has walk-forward anomalies-only 0: the June anomaly was missed, and the other blocks' anomaly segments were missed even when a rare event in the same block was hit. The selection rule remains the highest walk-forward combined F0.5, then fewer parameters, then the name. It was not changed after the test scores.

**Telemanom-ESA.** The published weights were trained on Mission 1 data that includes these holdout blocks, so the walk-forward number is a holdout of the threshold only. The model stays in the table and out of `choose_candidate`. Walk-forward combined 0.4292680787178572, anomalies-only 0. Test combined 0.08185802571735683, anomalies-only 0.013808248994046422, rare hits 27/36. That is not the paper's 0.178. The threshold is the causal one chosen here.

**Pruned Telemanom-ESA, not run.** It is the same LSTM. DMLR Appendix C.4.1 sets `min_error_value` to 0.007 and keeps the Hundman dynamic threshold: smoothed error, an epsilon search over z in 2.5..12 inside a window that includes the samples being scored, and sequence pruning with `p = 0.13`. That window looks ahead and uses other sequences in the window, so it is not causal. The published `anomaly_scores_Pruned.ts` has 521280 rows, not this 7364161-row test. The shipped `hyper_params.json` has `min_error_value` 0, 1000 epochs, and patience 300, not the paper's lightweight schedule of 35 epochs, patience 10, and `min_error` 0.007. Retraining that schedule was timed at 0.5906 s/step, 35000 steps, about 5.74 hours, above the 2 hour cutoff. The published combined 0.786 was not reproduced.

**Chronos-2, offline.** Context 512 and horizon 64 were fixed before the pilot. This run measured `amazon/chronos-2` at 0.1636 s/block, which projects to 5.23 hours for the test set, above the 2 hour cutoff, so that checkpoint was not scored. `autogluon/chronos-2-small` at batch 8 measured 0.0304 s/block, which projects to 0.97 hours, under the cutoff, so the full span was scored. The point forecast is the quantile closest to 0.5. The forecast at a block uses only samples before the block. The static or trailing threshold is fit on nominal errors in that past span (the walk-forward year plus the test horizon), not on all seven training years, because forecasting the whole training series would put the run over the cutoff. It is not an on-board candidate. Walk-forward combined 0.010850757947167068, anomalies-only 0. Test combined 0.040161155528262237, anomalies-only 0.00851939840183502, rare hits 31/36. `chronos-forecasting` 2.0.0 was installed in this environment and is not pinned in `requirements.txt`, because that pin would move the CPU torch build. Weights stay in the Hugging Face cache and are not committed.

**Layout.** `pipeline/stage2.py` is the command (633 lines). The search lives in `pipeline/stage2_search.py`, the TCN loop in `pipeline/stage2_tcn.py`, block scoring in `pipeline/stage2_score.py`, and the Chronos pilot in `pipeline/chronos_ref.py`. The stage 1 gate is still exactly 0.25268680372486935.

**Command.** `python -m pipeline.stage2 --data-dir data` exited 0. The log line is `GATE_OK True`.

Upstream sources:

- Scorer and preprocessing: the same ESA-ADB commit as stage 1, `c0b6b7273e3700c22a2fc02187bf2ae293e7027d`. Telemanom training and inference are `TimeEval-algorithms/telemanom_esa/telemanom/modeling.py`, `algorithm.py`, and `generators.py`. Telecommand encoding is `notebooks/data-prep/utils.py`.
- Paper: Kotowski et al., DMLR 2026, [v03-23](https://data.mlr.press/assets/pdf/v03-23.pdf). Mission 1 lightweight combined: Global STD5 0.253, Telemanom-ESA 0.178, pruned Telemanom-ESA 0.786. Anomalies-only: pruned Telemanom-ESA 0.968, Global STD5 0.211, Telemanom-ESA 0.090.
- Kaggle finalists, read as context only. The official final leaderboard score cited for first place is 0.865 on a hidden test set. Those solutions use centered windows. This stage does not. Nikzad's write-up searches a global IQR multiplier and keeps channel 41 or the sum of channels 41–46. Verde's write-up scores a pretrained Telemanom autoencoder on channels 41–46 with a centered IQR window of length 140000, alpha 3, beta 4.
- Published weights: Kaggle model `kotrix/telemanom-esa-baseline-channels41-46`, TensorFlow2 variation `default`, version 1, by Krzysztof Kotowski. The model card lists license CC BY 3.0 IGO and points at Zenodo record 12528696 (dataset v1) and the ESA-ADB framework. This repository scores Zenodo record 15237121 (v2). The card's own test files are not the benchmark test used here. See Telemanom-ESA below.

## Causality

**Built.** Every alarm at time t is a function of samples at times ≤ t, plus fences that were frozen before the test split or that were computed from a trailing window ending at t.

**Choice.** No centered window, no future sample, and no statistic of the test split. The first revision chose hyperparameters by corrected event-wise F0.5 on the validation tail only. That tail is `2006-10-01` through `2007-01-01` inclusive, the same dates as stage 1, and it contains 2 anomalies and 1 rare nominal event. The revision section replaces that single tail with walk-forward blocks. The test set is still not used to choose anything.

**Alternatives.** Centered IQR, as in the Kaggle write-ups, was rejected because it reads future samples. Fitting fences on the whole training file, including the validation tail, was rejected for the new detectors because the tail is the only split left for choosing hyperparameters. Global STD is unchanged and still fits on all training rows, validation included, because that is the stage 1 gate.

**Deviation.** The validation event count is the benchmark filter, not a hand-picked subset. With one rare event and two anomalies, a detector can score 0.714 by hitting only the rare event at precision 1 (recall 1/3) and still score 0 in anomalies-only mode. That happened. It is reported as measured, not treated as a stable ranking.

## Data reuse and the Deflate64 member

**Built.** `pipeline/stage2.py` calls stage 1's `load_prepared` and reuses `data/derived/mission1_lightweight_v1.npz` when `--use-cache` is set (the default). `ensure_extracted` calls `ensure_mission_dir` and, only if that raises `NotImplementedError`, runs the system `unzip`.

**Choice.** Stage 1's loader, split, and Global STD path are not edited. The stage 2 command rescores Global STD5 and requires the combined F0.5 to be exactly `0.25268680372486935`.

**Upstream.** `channels.csv` inside `ESA-Mission1.zip` is compression method 9 (Deflate64). CPython 3.12's `zipfile` raises `NotImplementedError` on that member. The rest of the archive is stored or ordinary deflate. Info-ZIP `unzip` 6.00 extracts it. The pipeline never reads `channels.csv`.

**Deviation.** Stage 1's unzip function is unchanged, so a clean machine that has not extracted the zip yet still fails inside stage 1 on `channels.csv`. Stage 2 catches that one error and retries with `unzip`. The MD5 check is still stage 1's check.

## Causal IQR

**Built.** `models/iqr.py` and `models/rolling.py`. Quartiles use NumPy's linear quantile (the default). The trailing implementation is an order-statistic tree in `models/rolling_quantile.cpp`, compiled locally to `models/_rolling_quantile.so`. That binary is gitignored. A unit test checks it against `numpy.quantile` on a short series.

**Choice.** Two families.

Global fences are fit once, on the fit mask, which is the training rows before the validation tail. A channel's Q1 and Q3 use rows where that channel's label is 0. The sum's Q1 and Q3 use rows where every channel is nominal. A sample alarms when it is strictly outside `[Q1 - beta * IQR, Q3 + alpha * IQR]`. Scopes, all driven by `IQRSpec` rather than a channel name:

- `per_channel`: each column has its own fence.
- `sum`: the fence is on the sum of the columns, and a sum alarm is written onto every column so the benchmark's global max sees it.
- `per_or_sum`: the union of those two.
- `column` and `column_or_sum`: the same rules for one column index.

The searched global multipliers are 1.5, 3.5, 6, 10, and 15, with alpha = beta. Nikzad's published pick is alpha 3.5 on channel 41 or the sum. That point is inside the grid. The grid also tries the other columns, because hardcoding channel 41 would be a per-channel special case. On this validation tail the winner was column index 0, alpha 1.5, no post-processing. Column 0 is `channel_41` only because the lightweight names are sorted. The test score of that winner is poor (combined F0.5 about 0.046). Selection did not look at that test score.

Trailing fences recompute Q1 and Q3 at time t from `values[max(0, t - window + 1):t + 1]`. Windows are 2880 (one day at 30 seconds), 20160 (seven days), and 140000 (Verde's length, but trailing rather than centered). Multipliers are 1.5, 3, 3.5, and 6, alpha = beta. Scopes are `per_channel`, `sum`, and `per_or_sum`. Column scopes were left out of the trailing grid: each trailing fit is already a full pass over the validation history, and the global search had already tried every column. The validation winner was the sum, alpha = beta = 6, window 20160, then post-processing `k = 3` and extend 0.

A zero IQR collapses the fence to the quartile, so any difference from that quartile alarms. That is the same strict inequality as a non-zero IQR.

**Alternatives.** A centered window of 140000 was rejected as non-causal. Fitting the global quartiles on all training rows, including validation, was rejected so the validation score is not computed on the same rows that set the fence. Using the test series to pick alpha was rejected. Smoothing with a future-aware filter was rejected.

**Deviation.** Verde's alpha and beta are asymmetric (3 and 4) and the window is centered. The value IQR grid uses alpha = beta. Asymmetric pairs are in the error-threshold grid, not here. The trailing window at the start of a series is shorter than `window` until enough past samples exist. The test series is prefixed with the last `window - 1` training samples so the first test row has a full window. Those training samples are in the past of the first test row.

## Post-processing and telecommand suppression

**Built.** `models/postprocess.py`. `require_k` keeps an alarm only when it is the end of k consecutive alarms on that channel. `extend_forward` then copies an alarm onto the next `steps` rows. Both look only backward or write only forward.

**Choice.** The pair `(k, extend)` is chosen after the fence, not jointly with it. `k` is 1, 3, or 5. `extend` is 0, 2, or 10. The first pair in that order wins a tie, and the search starts at `(1, 0)`, so a tie keeps the raw fence. The same greedy step is used for error thresholds.

Telecommand suppression is a second greedy step on the IQR family that won validation. A priority ≥ 3 telecommand indicator (see below) clears alarms on that row and on the next `hold` rows. Holds are 0, 1, 5, and 20. A tie keeps the smaller hold, so hold 0 wins when suppression does not help. On the measured run every hold scored the same validation F0.5 as the unsuppressed trailing IQR, so hold 0 was kept and no `iqr_tc_suppress` row was added.

**Alternatives.** A joint grid of fence times post-processing was rejected because the validation tail has three events and a larger grid would only add more ways to memorize them. Suppressing before the fence search was rejected for the same reason. Backward extension (writing an alarm onto earlier rows) was rejected because it uses a future detection.

**Deviation.** Greedy selection can miss a pair that is worse alone and better together. With three validation events that risk is real and is stated here. The frozen winner is still scored with unmodified `ESAScores` and no run limit. During the search, a validation candidate with more than 8000 global-alarm runs is recorded as F0.5 0 and cannot win. Affiliation inside the scorer is the slow part of a chattering series. The limit was set so the search would finish. It is not a change to the scorer.

## Error thresholds

**Built.** `models/error_threshold.py` and `search_error_threshold` in `pipeline/stage2.py`.

**Choice.** The forecaster and Telemanom-ESA produce a non-negative absolute error per channel. Two causal rules:

- Static: one quantile of the absolute error on nominal validation rows (every channel label 0), among 0.99, 0.995, and 0.999. An alarm is a strict exceedance. The quantile is frozen and applied to the test errors unchanged.
- Trailing: the same IQR fence as above, on the error series, windows 2880, 20160, and 140000, pairs `(alpha, beta)` of `(1.5, 1.5)`, `(3, 3)`, `(3, 4)`, and `(3.5, 3.5)`. `(3, 4)` is Verde's pair. The window is trailing. Because the error is an absolute value, a negative lower fence never fires. The upper fence is the one that matters when the IQR sits above zero.

Post-processing is the greedy step from the previous section. The validation nominal mask is the only fit set for the static quantile. Test errors are not in that quantile.

**Deviation.** The TCN's best validation scores in this grid were all the static quantile 0.999, not the trailing IQR. Several raw error series chatter enough to hit the 8000-run skip, so those configurations contribute a recorded 0 rather than a real F0.5. Raising alpha above 3.5 after seeing that was not done. The grid stays the one declared before the test scores.

## Small causal forecaster

**Built.** `models/forecaster.py`. `CausalForecaster` is a stack of left-padded dilated convolutions, ReLU, then a linear head. `train_forecaster` fits weights. `absolute_errors` only runs them. The head predicts the next sample of the target channels. Extra input columns are not targets.

**Choice.** A 1D convolutional stack rather than a GRU, because the later quantization stage has an easier time with convolutions. Width 16, kernel 5, dilations `(1, 2, 4)`, no dropout. The past window is 64 samples. The anomaly score is the absolute error in the original units, not in the normalized units. Parameter count is 3190 without telecommands and 4070 with the 11 telecommand columns. Seeds are 0, 1, and 2, applied to `torch.manual_seed` and the NumPy generator. The reported spread is the sample standard deviation (`ddof=1`) of the three test F0.5 values. That mean is not a candidate. Each seed is its own candidate, with the threshold that seed chose on validation.

Training: Adam, learning rate `1e-3`, batch 512, at most 3 epochs, patience 2 on validation mean squared error. Each epoch is a shuffled pass over fit-mask positions that have a full window (13865 steps on this split). The best validation-MSE weights are restored. Early stopping does not look at F0.5. At most 20000 validation positions are drawn for that MSE, with the same seed, so the subset is not chosen by score. Annotated anomalies stay in the training windows. The benchmark's training file contains them, and the task says to keep them. Normalization mean and standard deviation use nominal rows inside the fit mask only. A zero standard deviation becomes 1. The validation tail is not in the fit mask, so it does not set the scale.

**Alternatives.** A GRU of similar size was rejected for the quantization path, not because it would score worse. A longer window (250, matching Telemanom) was rejected for this small net so the on-board context stays short. More than 3 epochs was rejected on a CPU budget that also had to leave room for the other detectors. Dropping annotated anomalies from the windows was rejected because the benchmark does not drop them. Choosing the epoch by validation F0.5 was rejected so the training loop does not chase three events.

**Deviation.** The loss is one-step error in normalized units. The score is one-step absolute error in original units. Those are not the same scale, and the threshold is applied to the original-unit error. Validation MSE can include annotated rows, because the mask is the time split. The best checkpoint is the lowest MSE, not the last epoch. Seed 2 without telecommands had a worse third epoch and restored the second (validation MSE 0.12034). The other five runs had their best MSE on the third epoch: 0.120287, 0.117298, and 0.12034 for the three seeds without telecommands, and 0.124116, 0.118508, and 0.119583 with telecommands.

## Telecommands

**Built.** `pipeline/telecommands.py`. Priority ≥ 3 names come from `telecommands.csv` (`Priority`, `Telecommand`). Eleven commands, none missing. `encode_telecommands` inserts a 0 one step before an isolated impulse and one step after it, matching the prep script's neighbourhood test, so forward-fill keeps the peak. The full series is encoded, then split, then resampled with the stage 1 hold, then placed on the shared grid with forward-fill. Leading gaps are 0.

**Choice.** Two uses, both optional and both answered with numbers.

1. Extra input channels on the TCN (`tcn_tc`). The commands are inputs only. The targets stay channels 41–46.
2. Suppression after the winning IQR, described above.

On the measured run, suppression holds 0, 1, 5, and 20 all scored validation combined F0.5 0.7142857142857143. Hold 0 was kept. Priority ≥ 3 indicators did not change the selected IQR detector.

The TCN with telecommands did not beat the TCN without them on validation by a margin that matters on three events: the best with-commands seed (`tcn_tc_seed0`) scored 0.3332887864207306 and the best without (`tcn_seed2`) scored 0.33326549934991656. Both lose to trailing IQR. On the test set the with-commands seeds alarmed 15, 11, and 12 of 36 rare nominal events. The without-commands seeds alarmed 35, 33, and 18. Test combined F0.5 stayed near 0.02 for the with-commands seeds and for `tcn_seed2`, and near 0.001 for the other two. So the indicators reduced rare-nominal hits relative to the no-command TCN and did not produce a better validation score than trailing IQR. The test comparison is reported; it was not used to pick the candidate.

**Alternatives.** Back-fill onto the grid was rejected because it would copy a later command onto earlier rows. Using commands below priority 3 was rejected because the benchmark's telecommand filter is priority ≥ 3. Putting the command bits into the IQR fences as extra channels was rejected. The IQR question asked here is whether a command mask removes false alarms, which is the suppression trial.

**Deviation.** The prep script's encoder is a Python loop over timestamps. This one uses `searchsorted`. The inserted times are the same rule: a neighbour is missing when the count of samples inside one resampling step is 1. Alignment does not back-fill. The stage 1 grid shortcut, which only needed command spans, is unchanged. The train nonzero fraction after alignment was `2.76524e-06`. The cache is `data/derived/mission1_tc_priority3_v1.npz` and is gitignored.

## Telemanom-ESA

**Built.** `models/telemanom.py` and `pipeline/telemanom_esa.py`. The network is two LSTMs of 80 units and a linear map to 6 channels times 10 steps, which is `modeling.py`'s architecture. Dropout in that file is 0.3 and is inactive at inference, so the module has no dropout parameters. The error at time t is the absolute difference, in original units, between the first of the 10 predicted steps and the sample at t. The input is `values[t - 250:t]`. Keras stores one LSTM bias. PyTorch stores two. The Keras bias is copied onto the input bias and the recurrent bias is set to zero. A check against TensorFlow 2.18.1 on a random batch of 32, before TensorFlow was uninstalled, had a maximum absolute difference of about `8.3e-7`. TensorFlow is not a project dependency. It pulled NumPy off the pin, so it was removed and NumPy was restored to 2.1.3. Reading `model.h5` uses `h5py==3.12.1`.

The Keras file has 84220 parameters. The PyTorch module stores 640 extra bias numbers that stay zero. The table reports 84220.

**Choice.** Use the published weights if an anonymous download succeeds. Do not sign in to Kaggle. Do not train the architecture on this CPU when the weights are in hand.

The anonymous GET of

`https://www.kaggle.com/api/v1/models/kotrix/telemanom-esa-baseline-channels41-46/TensorFlow2/default/1/download`

returned HTTP 200 and a redirect to object storage. The redirect address is a signed capability and is not written into the repository, the results table, or this note. The archive sha256 is `e1288ab578be8abaa63654e6abe79a9df291ee16ba21e2c9eb772752e1a874d7` (65829258 bytes). `model.h5` sha256 is `6c4534dcb55d93b5a1f5673e43335d838d2a2bd8d469c65fce9dfb897d825346`. License on the model card: CC BY 3.0 IGO. The variation line says "Other (specified in description)", and the description is that CC BY line.

The archive also contains `model.h5.reconstruction.csv` and `docker-algorithm-scores.csv`. Both have 521280 rows and no header. That is not the 7364161-row benchmark test, so those files are not passed to `ESAScores`. The model card calls them scores "for the test set" and links Zenodo v1. This command runs `model.h5` on the v2 series this repository already resampled. Scale is the shipped `model.h5.means` and `model.h5.stds` (nominal training statistics from the publisher), not the Global STD means.

The error series is thresholded with the same validation-only grid as the TCN. The weights are an on-board candidate under the selection rule, even though an LSTM is a worse quantization target than the TCN. The rule is validation F0.5, then fewer parameters, then name. Quantizability does not override that. If this model's validation score does not beat trailing IQR, trailing IQR stays the candidate and the LSTM is still reported.

A from-scratch training run was timed and not started. A PyTorch stand-in of one train step (batch 64, window 250, two LSTM layers of 80, dropout 0.3) took 0.5906 seconds. `algorithm.py` uses 35 epochs of at most 1000 steps, which projects to 5.74 hours, above a 2 hour cutoff that was set before any detection score. The paper's lightweight configuration doubles patience to 20. The model card says the published training took 8 hours on a GPU. Neither schedule was run. The published `hyper_params.json` in the archive says `layers: [80, 80]`, `epochs: 1000`, `early_stopping_patience: 300`, `min_error_value: 0`, channels 41–46. Those fields describe the file that was shipped. They were not re-tuned here.

**Alternatives.** Logging in to Kaggle was rejected. Scoring the 521280-row reconstruction as if it were the benchmark test was rejected. Installing TensorFlow as a permanent dependency was rejected after the PyTorch copy matched a TensorFlow forward pass; TensorFlow also replaced NumPy 2.1.3 with 2.0.2. A centered IQR on this error, which is Verde's scoring of a pretrained Telemanom, was rejected as non-causal. Treating the published 0.178 as our score was rejected. That figure is the benchmark's own thresholding of Telemanom-ESA. Ours is causal thresholding of the published weights' one-step error, and it will not match 0.178 by construction.

**Deviation.** Upstream `batch_predict` takes `[:, 0, :]`, which is the first horizon step, and prepends the first window of the series when it writes a reconstruction file. This code does not prepend predictions. Rows before index 250 stay invalid and do not alarm. The test split is prefixed with the end of training so the first test rows have a real window. Pruning (`min_error` and the pruned score file) is not applied. The benchmark's pruned Telemanom-ESA number (0.786 combined, 0.968 anomalies-only) is a different system. v1 and v2 channel files were not byte-compared. Stage 1's reading of the plan review is that v2 changes `channels.csv` and not the series. If that is wrong, these weights are being applied to a series they were not trained on. The means in the archive (about 0.810, 0.784, 0.770, 0.796, 0.812, 0.767) are close to the stage 1 Global STD means but are not the same numbers, which is expected if the nominal mask or the float rounding differs.

## Chronos-2

**Built.** `pipeline/reference_models.py` `chronos_report`. Context 512 and horizon 64 were fixed before any timing. A full test pass would be `ceil(7364161 / 64) = 115066` blocks. The cutoff is 2 hours. Chronos-2 is not an on-board candidate and is not passed to `choose_candidate`.

**Choice.** The package `chronos-forecasting` is not installed. No block was timed. The full test was not started, and a subsample was not scored as a benchmark number. The row in the results table says not run for that reason.

**Alternatives.** A multi-gigabyte weight download in front of the on-board detectors was rejected. Scoring a short slice and reporting it next to the official F0.5 was rejected.

**Deviation.** The task allows a documented subsample or Chronos-2-small when a pilot shows the full test is impractical. There is no pilot measurement, so there is no subsample score either. This is a gap, not a hidden run.

## Selection

**Built.** `models/selection.py`.

**Choice.** Among detectors that ran and are on-board, pick the highest validation combined corrected event-wise F0.5. Break ties by fewer parameters, then by name ascending. Test scores are not attributes of the candidate. Chronos-2 is excluded. The mean of the TCN seeds is a report, not a candidate. The chosen detector's test alarms are the score file `data/derived/mission1_lightweight_stage2_scores.csv` (headerless, one 0/1 column per channel).

The first revision selected `trailing_iqr` on the single validation tail: sum, alpha = beta = 6, window 20160, `k = 3`, extend 0, validation combined F0.5 `0.7142857142857143`, 0 learned parameters. That tail had three events. The revision section at the top of this note replaces that ranking. The current winner is still `trailing_iqr`, now sum, alpha = beta = 6, window 20160, `k = 1`, extend 2, walk-forward combined 0.5158693034304832. Test combined 0.5437977117460051, anomalies-only 0.22461676276390555, rare hits 17/36. The first-revision test figures 0.39987261659698053 / 0.3075792510393329 / 6 of 36 belong to the old `k = 3`, extend 0 fence and are not the current scores.

The neural target for stage 3 is `tcn_w253_seed0` (7078 parameters), walk-forward combined 0.23908347757130208, test combined 0.023397074243605164, anomalies-only 0.003681925329386188, rare hits 22/36. Telemanom-ESA stays in the table and out of selection.

**Alternatives.** Picking by test F0.5 was rejected. Picking the neural model because it can be quantized, despite a worse validation score, was rejected. The rule is the validation score. Averaging the three TCN seeds into one candidate was rejected. Each seed has its own threshold.

## Output and the one command

**Built.** `python -m pipeline.stage2 --data-dir data`.

**Choice.** The command checks the zip when needed, reuses the stage 1 cache, rescores Global STD5, fits or loads the IQR choice, trains or loads the six TCN seeds, scores Telemanom-ESA when the archive matches the recorded hash, wrote every single-tail score to `results/stage2_validation_grid.csv`, writes the score file for the chosen detector, and prints `results/stage2_results.csv`. That grid was the first revision's search. This revision records per-block scores in `results/stage2_results.csv` instead, so the old grid is not kept. Affiliation's prints go to `data/derived/stage2_affiliation.log` so they do not break the table. Flags: `--download/--no-download`, `--full-grid/--no-full-grid`, `--use-cache/--no-use-cache`. Exit status is 0 only when the Global STD5 combined value is exactly the stage 1 gate.

**Deviation.** An all-zero alarm series still makes unmodified `ESAScores` raise `ValueError: zero-size array to reduction operation maximum which has no identity` after the event-wise F has been computed as 0. Stage 2 catches that one message and records F0.5 0 with note `no_predicted_events`. Any other `ValueError` is re-raised. The scorer file is not edited. Cached weights, errors, and the IQR JSON live under `data/derived/` and are not committed. A second run with `--use-cache` does not refit them.

## Tests

**Built.** `tests/test_iqr.py`, `tests/test_forecaster.py`, `tests/test_telemanom.py`, `tests/test_selection.py`, `tests/test_telecommands.py`, plus the stage 1 tests, which were not weakened.

**Choice.** No test needs the dataset. Trailing quartiles match `numpy.quantile` and ignore a change to future samples. Global and rolling IQR alarms before a cut do not change when samples at the cut and after it change. `fit_quartiles` ignores a row outside the mask and ignores a nominal row that is outside the mask even if that row is huge. Static error quantiles do the same: including a large error in the fit mask changes the alarm, leaving it outside does not. The TCN's next-step error and the Telemanom window have the same causality check, and the invalid prefix has length equal to the window. The Telemanom Keras parameter count is 84220. The score file is headerless `uint8` 0/1. `choose_candidate` ignores an off-board detector with a perfect score and breaks ties by parameter count then name.

**Deviation.** The order-statistic tree is compiled on first use. The tests exercise it. The published `model.h5` is not in the tests. Causality of Telemanom is checked on a randomly initialized copy of the same module.

## Assumptions

- The stage 1 cache is the series Global STD was scored on. Stage 2 does not resample a second way.
- Validation combined F0.5 is the right selection number even though the tail has three events.
- A sum alarm written on every channel is the right way to show a subsystem rule to a scorer that takes the max across channels.
- The published Telemanom weights are the organizers' baseline for channels 41–46, and the PyTorch copy is close enough to the Keras forward pass that the residual `1e-6` is not a different detector.
- Priority ≥ 3 is the benchmark's telecommand filter, and "does it help?" is answered by validation F0.5 first and by the rare-nominal test count as a reported side result.

## Known limits

- The validation tail has 2 anomalies and 1 rare nominal event. Rankings that differ only in the fourth digit are the same three-event outcome.
- Post-processing is chosen after the fence, not jointly. The 8000-run search skip records a 0 without calling affiliation. The frozen detector is scored without that skip.
- The TCN error grid stops at alpha 3.5. Chatter above that was not given a wider fence after the fact.
- Telemanom-ESA was not trained here. The published reconstruction file was not scored. Pruned Telemanom-ESA was not run. The published 0.178 and 0.786 are context, not this table's "ours" column.
- v1 and v2 series files were not byte-compared.
- Chronos-2 (`amazon/chronos-2`) was timed and not scored: 0.1636 s/block projects to 5.23 hours, above the 2 hour cutoff. `autogluon/chronos-2-small` was scored on the full span. Test combined 0.040161155528262237, anomalies-only 0.00851939840183502, rare hits 31/36. The first-revision Chronos section below still records the unrun plan; the revision is the measured result.
- Rare-event classes seen in training (Appendix C.2.5) are still not counted.
- The copied affiliation sources still emit `SyntaxWarning` on Python 3.12. Those files were not edited.
- Stage 3 has nothing to quantize for the selected IQR rule. The neural target is `tcn_w253_seed0` (7078 parameters), chosen by walk-forward mean, not by the test score.

## What the run measured

Command, from the repository root:

```bash
python -m pipeline.stage2 --data-dir data
```

The current measured table is `results/stage2_results.csv`. The first-revision single-tail numbers below are kept only as the historical record of that run. Where they disagree with the revision section, the revision is current: trailing IQR test combined 0.5437977117460051, anomalies-only 0.22461676276390555, rare hits 17/36; Chronos-2-small test combined 0.040161155528262237, anomalies-only 0.00851939840183502, rare hits 31/36.

The stage 1 cache loaded. Fit rows 7099200, validation rows 264961, validation events 2 anomalies and 1 rare nominal, test events 29 anomalies and 36 rare nominal. Global STD5 combined was `0.25268680372486935` (`GATE_OK True`). Eleven priority ≥ 3 telecommands, none missing. The command exited 0. `selected` is 1 only on `trailing_iqr`.

First revision, single validation tail, unmodified `ESAScores`:

| Detector | Split | Combined F0.5 | Anomalies-only F0.5 | Rare nominal hits | Parameters |
| --- | --- | ---: | ---: | ---: | ---: |
| Global STD5 | test | 0.25268680372486935 | 0.21136388870820877 | 4/36 | 0 |
| global_iqr (column 0, a=1.5, k=1) | validation | 0.33333130853824344 | 0.0 | 1/1 | 0 |
| global_iqr | test | 0.04605753218959689 | 0.025903554007404427 | 6/36 | 0 |
| trailing_iqr (sum, a=6, window 20160, k=3) | validation | 0.7142857142857143 | 0.0 | 1/1 | 0 |
| trailing_iqr | test | 0.39987261659698053 | 0.3075792510393329 | 6/36 | 0 |
| Telemanom-ESA (q=0.999, k=3, ext=10) | validation | 0.7142365437020481 | 0.0 | 1/1 | 84220 |
| Telemanom-ESA | test | 0.02567372986441384 | 0.004869498206865647 | 22/36 | 84220 |
| tcn seed 0 (q=0.999, k=1, ext=10) | test | 0.001080575606827074 | 0.00025862761959505174 | 35/36 | 3190 |
| tcn seed 1 (q=0.999, k=1, ext=10) | test | 0.000985250153340696 | 0.0002629412433059027 | 33/36 | 3190 |
| tcn seed 2 (q=0.999, k=3, ext=10) | test | 0.022498968566981078 | 0.004000745638866247 | 18/36 | 3190 |
| tcn mean (sample std 0.012393524679707182 combined) | test | 0.008188264775716282 | 0.001507438167255734 | hits 35, 33, 18 | 3190 |
| tcn_tc seed 0 (q=0.999, k=5, ext=10) | test | 0.022255228271592372 | 0.00479336346422514 | 15/36 | 4070 |
| tcn_tc seed 1 | test | 0.02001336015877583 | 0.005453569643337066 | 11/36 | 4070 |
| tcn_tc seed 2 | test | 0.016480393244236845 | 0.004192766723979679 | 12/36 | 4070 |
| tcn_tc mean (sample std 0.0029113727417280615 combined) | test | 0.019582993891535016 | 0.004813233277180628 | hits 15, 11, 12 | 4070 |

Current revision, official test split, unmodified `ESAScores`:

| Detector | Combined F0.5 | Anomalies-only F0.5 | Rare nominal hits | Parameters |
| --- | ---: | ---: | ---: | ---: |
| Global STD5 | 0.25268680372486935 | 0.21136388870820877 | 4/36 | 0 |
| trailing_iqr (sum, a=6, window 20160, k=1, ext=2) | 0.5437977117460051 | 0.22461676276390555 | 17/36 | 0 |
| tcn_w253_seed0 | 0.023397074243605164 | 0.003681925329386188 | 22/36 | 7078 |
| Telemanom-ESA | 0.08185802571735683 | 0.013808248994046422 | 27/36 | 84220 |
| Chronos-2-small | 0.040161155528262237 | 0.00851939840183502 | 31/36 | offline |

Published context, not remeasured here: Telemanom-ESA combined 0.178 and anomalies-only 0.090; pruned Telemanom-ESA combined 0.786 and anomalies-only 0.968. Kaggle's official first-place score of 0.865 is on a hidden test set and used centered windows this stage does not allow.

Chronos-2: `amazon/chronos-2` was timed at 0.1636 s/block and not scored. `autogluon/chronos-2-small` was scored. See the revision section.
