# Stage 1 design record

This note is the design record for the Mission 1 verification pipeline. Each section says what was built, the choice that was made, the alternatives that were rejected, the upstream source it follows, and any deviation. Assumptions, limits, and checks that were not run are collected at the end.

Upstream sources cited below:

- Preprocessing: `notebooks/data-prep/Mission1_semisupervised_prep_from_raw.py` and `notebooks/data-prep/utils.py` in [kplabs-pl/ESA-ADB](https://github.com/kplabs-pl/ESA-ADB) at commit `c0b6b7273e3700c22a2fc02187bf2ae293e7027d`.
- Experiment wiring: `mission1_experiments.py` and `timeeval/core/experiments.py` at that commit.
- Baseline: `TimeEval-algorithms/std/std_alg.py` at that commit.
- Scorer: `timeeval/metrics/ESA_ADB_metrics.py` at that commit, copied to `eval/official_esa/ESA_ADB_metrics.py`.
- Paper: Kotowski et al., DMLR 2026, [v03-23](https://data.mlr.press/assets/pdf/v03-23.pdf). Table 16 and Table 18 are the Mission 1 lightweight numbers. Table 21 is the event counts. Table 23 phase 5 is the 84-month training length that matches Table 16. Appendix C.4.2 describes Global STD. Appendix C.2 describes the metric.

## Data download and checksums

**Built.** `pipeline/download.py` (`download_mission1_zip`, `verify_mission1_zip`) and `pipeline/checksums.py` (`md5_file`, `verify_md5`). `pipeline/stage1.py` `ensure_mission_dir` calls them. Constants live in `pipeline/mission.py`: record `15237121`, file `ESA-Mission1.zip`, size `3776246073`, MD5 `9770ad12ed730238f37c42d5c27ab436`.

**Choice.** Download only Mission 1 from the v2 record. Stream the body to `data/ESA-Mission1.zip`. If a partial file exists, send an HTTP Range request and append. After the byte size matches, compute MD5 in 8 MiB chunks and compare it with the Zenodo metadata. Unzip into `data/` only when `labels.csv` is not already present.

**Alternatives.** Downloading all three mission zips was rejected because stage 1 scores Mission 1 only, and the other two archives are about 4 GB each. Trusting the Zenodo HTML page without the API checksum was rejected because the task asks for a check against the record metadata. Verifying inner files against Zenodo was not possible: the record's `files` array lists checksums only for the three zip archives.

**Upstream.** Zenodo API `https://zenodo.org/api/records/15237121`, file key `ESA-Mission1.zip`. The ESA-ADB README tells the user to place `ESA-Mission1` under `data/`. v1 record `12528696` is not used.

**Deviation.** None on the checksum itself. The downloader resumes with `Range`, which the benchmark scripts do not do.

## File loading

**Built.** `pipeline/load.py` `read_series`, `series_path`, `list_series_names`.

**Choice.** `pandas.read_pickle` on each `channels/<name>.zip` or `telecommands/<name>.zip`. A Series is turned into a one-column frame. The column is renamed `value`. The index is forced to a timezone-naive `DatetimeIndex`. Duplicate timestamps, if any, keep the last row. A non-monotonic index is sorted.

**Alternatives.** Parsing the pickle by hand was rejected because the benchmark uses `pd.read_pickle` and the files are standard pandas pickles. Loading every channel into one frame was rejected because Mission 1 does not fit comfortably in memory that way; series are read one at a time.

**Upstream.** `process_dataset` in the Mission 1 prep script: `pd.read_pickle(channels/<param>.zip)`, then `rename(columns={param: "value"})`. Telecommands do the same, then `pd.to_datetime` on the index and `drop_duplicates` on the index. Channel files in that script are not de-duplicated.

**Deviation.** Channel files are de-duplicated and sorted when the index needs it. The prep script does that only for telecommands. If a channel file is already unique and sorted, the frames match. The run prints a line when duplicates are dropped. Pandas 2 is used instead of the benchmark's pandas 1.5; `read_pickle` of these frames does not depend on that.

## Resampling

**Built.** `pipeline/preprocess.py`: `resample_hold`, `restore_annotated_samples`, `align_to_grid`, `prepare_channel`, `apply_monotonic_derivative`.

**Choice.** For each target channel, in order:

1. If the numeric suffix is in `Mission.monotonic_channels` (4 through 11), replace the values with `np.diff(values, append=values[-1])`.
2. Write labels onto the irregular samples (see Label handling).
3. Split, then build a grid from `floor(first)` to `ceil(last)` at 30 seconds.
4. `reindex(..., method="ffill")`, then set row 0 to the original first row.
5. Restore annotated samples: a bin with two or more samples, a nominal last sample, and an earlier anomaly or rare event, is written onto the next grid timestamp. The written row is the last annotated sample in the bin.
6. Place the result on the shared grid and `ffill().bfill()` values and labels. Labels are cast to `uint8`.

The restore is vectorized with `factorize` and `bincount`. It keeps the same predicate as the prep script's `groupby(pd.Grouper)` loop, including `DataFrame.loc` appending a timestamp that sits past the grid.

**Alternatives.** Resampling with `resample("30s").ffill()` was rejected because it does not set the first row from the original sample and does not run the annotation restore. Interpolating was rejected because the benchmark specifies zero-order hold. Skipping the restore was rejected because it changes both the value and the label that Global STD uses when it drops non-zero labels. Doing the derivative with `series[-1]` was rejected on pandas 2, where that lookup is by label and raises. The last element of the NumPy array is the value pandas 1.5 returned for `series[-1]`.

**Upstream.** The steps above are the body of `process_dataset` for channels, with `resampling_rule = pd.Timedelta(seconds=30)`. Annotation codes are `AnnotationLabel` in `utils.py`: nominal 0, anomaly 1, rare event 2, and the `else` branch writes 3 (the enum's gap value). The prep script never writes the enum's invalid value 4. Channels 4–11 are the only derivative. Lightweight channels 41–46 are not in that range, so the derivative does not change their values. The rule is still applied so a later full-channel run uses the same function.

**Deviation.** The restore loop is vectorized. A unit test (`tests/test_preprocess.py`) checks the case the loop exists for: three samples in one bin, last nominal, middle anomalous, next grid point overwritten with the anomalous row. Empty bins are not visited; the original loop skips them with `len(group) <= 1`.

## Subset selection

**Built.** `pipeline/mission.py` `MISSION1.lightweight_channels`, the tuple `channel_41` through `channel_46`. `prepare_channel` is called only for those names. `other_series_spans` still opens the other channel files and the priority-filtered telecommands, and keeps only their resampled endpoints.

**Choice.** Score the published lightweight subset. Build the shared grid from every series the prep script would have included, so the lightweight columns sit on the same timestamps as `84_months.test.csv`.

**Alternatives.** Resampling all channels and telecommands into one wide frame was rejected. The prep script's own README says that step takes hours, and Global STD on this subset never reads the other columns, only the grid those columns define. Using only the six channels' own grid was kept as `python -m pipeline.stage1 --no-full-grid` so the difference can be measured. The default is the full grid.

**Upstream.** `subset_channels` in `mission1_experiments.py`. `telecommands_min_priority = 3` and `find_full_time_range` in the prep script. `encode_telecommands` inserts a 0 one step before the first sample and one step after the last when that neighbourhood contains only the event itself. Sparse command logs meet that condition, so the span used here is the raw span expanded by one step, then floored and ceiled. The command values are not features of Global STD (Appendix C.4.2: the algorithm cannot use telecommands).

**Deviation.** Telecommand files are not passed through the Python `encode_telecommands` loop. Only the one-step expansion of the time span is kept. A command series that already has a neighbour inside one step is expanded anyway. That can make the shared grid one step longer than the benchmark on that side. The stage 1 log prints the subset grid and the shared grid so the difference is visible. Non-target channels do not run the annotation restore, so a restored point past their own last grid stamp is not included. That restore writes at most one step past the end, and only for a bin that actually contains an annotation. Lightweight channels do run the restore, and their frames are what `grid_from_frames` reads via `index[0]` and `index[-1]`, matching `find_full_time_range`.

## Split boundaries

**Built.** `pipeline/splits.py` `slice_part` and `validation_mask`. Dates are `MISSION1.test_split` (`2007-01-01`) and `MISSION1.validation_start` (`2006-10-01`).

**Choice.** Training rows are `index <= 2007-01-01`. Test rows are `index > 2007-01-01`. Inside training, validation is `index >= 2006-10-01` and `index <= 2007-01-01`. Global STD fits on the whole training piece, validation included. The validation mask is counted and printed so the boundary is checked, and so a later forecaster can hold it out.

**Alternatives.** A 50/50 cut by row number was rejected. The task's "first half / second half" is the benchmark's 84-month phase, whose test half starts at 2007-01-01, not a median timestamp. Dropping the validation tail from the STD fit was rejected because `std_alg.py` computes mean and standard deviation on the training file as written, and that file includes the last three months. Training on an earlier phase (Table 23 phases 1–4) was rejected because the published 0.253 is phase 5.

**Upstream.** `dataset_splits["84_months"] = "2007-01-01"` and `test_data_split = "2007-01-01"` in the prep script. The train branch uses `index <= split_at`. The test branch uses `index > test_data_split`. `validation_splits["84_months"] = "2006-10-01"` in `mission1_experiments.py`. Telemanom's training code (`TimeEval-algorithms/telemanom/algorithm.py`) sends samples before that timestamp to fit and samples from that timestamp onward to validation.

**Deviation.** None on the comparisons. The sample exactly at 2007-01-01 is training. The sample exactly at 2006-10-01 is validation. Tests in `tests/test_splits.py` lock both.

## Label handling

**Built.** `pipeline/labels.py`: `load_labels`, `load_anomaly_types`, `merge_annotations`, `label_code`, `apply_channel_labels`, `events_inside_timestamps`, `select_channels`.

**Choice.** Read `labels.csv` and `anomaly_types.csv`. `labels.csv` has no category column. Its times end in `Z`. `load_labels` parses them with `pd.to_datetime(..., utc=True)` and then `Series.dt.tz_localize(None)`, so the UTC clock is kept and the timezone is dropped. Channel indexes are already timezone-naive, and the anonymized clocks match. Copy the last four anomaly-type columns onto the label rows by `ID`, last type-row winning if an ID repeats. On this file those four columns are `Category`, `Dimensionality`, `Locality`, and `Length`. `Class` and `Subclass` are not copied. On the irregular series, a sample whose timestamp lies inside `[StartTime, EndTime]` inclusive gets code 1 for `Anomaly`, 2 for `Rare Event`, and 3 for every other category. Those codes are carried by the same forward fill as the values. For scoring, drop label rows whose start is before the test grid's first timestamp or whose end is after its last timestamp, then keep rows whose `Channel` is one of the target channels. The category filter is not applied here. `ESAScores` applies it.

**Alternatives.** Clipping events to the test window was rejected because `Experiments.__init__` drops them with two inequalities instead. Filtering to anomalies before calling the scorer was rejected because anomalies-only mode still uses the other events to decide what is not a false positive (Appendix C.2). Building labels only on the 30-second grid, without painting the irregular samples first, was rejected because the fill and the restore both depend on labels that were written before the split.

**Upstream.** Label painting and the category `if/elif/else` are in the prep script. The time filter and the copy of `anomaly_types_df.columns[-4:]` are in `Experiments.__init__`. The per-channel filter `labels_df["Channel"].isin(channel_names)` is in `Experiment.evaluate`.

**Deviation.** The type-column copy uses `Series.map` after `drop_duplicates(ID, keep="last")` instead of the original row loop. The last row still wins. Missing IDs become NaN rather than the empty string the original writes first. Both fail the category membership test, so they stay out of the selected set. `label_code` maps NaN to 3, and the original maps the empty string to 3. Calling `tz_localize` on the Series itself would try to change the frame index and raises. The call is on `.dt`, which changes the values. A unit test locks the `Z` example `2004-12-01T20:42:15.429Z` to the naive timestamp `2004-12-01 20:42:15.429`.

## Scoring modes

**Built.** `eval/scoring.py` `score_modes`, `prediction_frame`, `COMBINED`, `ANOMALIES_ONLY`. The metric class is `eval/official_esa/ESA_ADB_metrics.py` `ESAScores`, imported by `eval/official_esa/__init__.py`.

**Choice.** Call `ESAScores(betas=0.5, select_labels=...).score` twice. Combined selects `Category` in `["Rare Event", "Anomaly"]`, which is the order in `mission1_experiments.py` and produces the metric name prefix `Rare Event_Anomaly`. Anomalies-only selects `["Anomaly"]`. The prediction argument is a two-column frame, `Timestamp` then `Score`, where `Score` is the maximum across channels cast to `uint8`. The label argument is the merged test table with `Channel` removed. The returned `EW_F_0.50` is the corrected event-wise F0.5. `EW_precision` in that dictionary has already been multiplied by the true-negative rate of nominal time. `alarming_precision` is the separate "one detection is enough" precision and is printed, not used as the gate.

**Alternatives.** Reimplementing the F0.5 formula was rejected because the task says to use ESAScores unchanged. Calling `metric.__call__` was rejected because the benchmark calls `.score` and `__call__` lives on the TimeEval base class, which this copy does not use. Reporting an uncorrected event-wise F0.5 was rejected because the official `score` method overwrites `precision` with the corrected value and does not return the uncorrected one. Computing it would mean editing the scorer.

**Upstream.** Metric construction is the `metrics = [...]` list in `mission1_experiments.py`. The global alarm is `y_scores.max(axis=1).astype(np.uint8)` in `Experiment.evaluate`, passed as `self.test_data_scores` with columns `Timestamp` and `Score`. Beta 0.5 is the paper's choice (Figure 17, Appendix D).

**Deviation.** `eval/official_esa/metric.py` is a three-method abstract base, not TimeEval's `Metric`. TimeEval's base imports scikit-learn and checks arrays inside `__call__`. `Experiment.evaluate` does not use `__call__` for `ESAScores`. `ESA_ADB_metrics.py` is byte-for-byte the upstream file, including the affiliation block and its `print` calls. Affiliation code under `eval/official_esa/affiliation_based_metrics_repo/` is the copy shipped in ESA-ADB. `portion` is pinned to `2.4.1`, the version in ESA-ADB `environment.yml`, because the scorer uses `portion` intervals and `.value` on timestamp bounds.

## Rare-nominal counting

**Built.** `pipeline/labels.py` `rare_nominal_alarm_count` and `count_categories`. `eval/scoring.py` `summarize_events` calls both.

**Choice.** After the same test-grid and channel filters used for scoring, count distinct `ID`s with `Category == "Rare Event"` and with `Category == "Anomaly"`. For the alarm count, take the global alarm (the max across channels). An event is hit when any alarm timestamp lies inside any of its segments, both ends inclusive. The report is `hit` out of `total`.

**Alternatives.** Counting alarm samples instead of events was rejected because the task asks for events. Requiring the alarm to fall on the event's own channel, rather than on the global alarm, was rejected because the benchmark's headline score uses the global max. Using the scorer's half-open predicted intervals instead of closed timestamp membership was rejected because "at least one alarm" refers to an output sample, and the output samples are the grid timestamps.

**Upstream.** The totals 36 and 29 are DMLR Table 21, Mission 1 lightweight test. The filter that defines which events are in the test set is `Experiments.__init__`. The global series is the one `ESAScores` sees.

**Deviation.** This count is not an ESAScores output. The paper's Appendix C.2.5 also talks about whether a rare-event class was seen in training. That class breakdown is not computed until the `anomaly_types.csv` columns are confirmed on the downloaded file. See the run log and the limits section.

## Baselines

**Built.** `models/global_std.py` `fit_means_stds` and `predict`. `pipeline/stage1.py` `run_baselines` fits once and predicts with `tol=5` (Global STD5) and `tol=3` (Global STD3).

**Choice.** Cast the resampled values to `float32` before the fit, matching `std_alg.py` `read_dataset`, which reads the preprocessed CSV with `dtype=np.float32`. Mean and population standard deviation (`np.std`, `ddof=0`) are taken on rows whose label is 0. A zero standard deviation becomes 1. A test sample alarms when it is strictly greater than `mean + tol * std` or strictly less than `mean - tol * std`. The result is `uint8`. Published numbers for Telemanom-ESA and pruned Telemanom-ESA are stored in `PUBLISHED_LIGHTWEIGHT_F05` and printed as `not run`.

**Alternatives.** Fitting in float64 was rejected because the benchmark's CSV reader narrows to float32 before `np.mean`. Tuning `tol` was rejected. The published tolerances are 3 and 5 (Appendix C.4.2 and the parameter table in Appendix D). Training an isolation forest was rejected for this stage. The published Mission 1 lightweight score is below 0.001, the fit is large, and the gate is Global STD5. Retraining Telemanom was rejected because it is a long neural-net run with seed variation (ESA-ADB issue 8) and it is not the deterministic gate. Writing our own threshold that ignores the label mask was rejected because Appendix C.4.2 says the mean uses nominal samples only, and `std_alg.py` implements that as `labels == 0`.

**Upstream.** `get_means_stds` and `execute` in `std_alg.py`. The training file is the 84-month train split. Phase 5 in Table 23 is the row that equals Table 16's 0.253.

**Deviation.** Means and standard deviations are kept in memory instead of `np.savetxt` to a `modelOutput` path. The arithmetic is the same. There is no CSV round trip between resampling and the float32 cast. The benchmark writes a CSV and reads it back as float32, which can change a value by a rounding ulp. If the gate does not match, that round trip is the first place to look. It was not added pre-emptively, because it is a second preprocessing path and the direct cast is what `dtype=np.float32` does to values that are already binary-float.

## Output contract

**Built.** `eval/contract.py` `check_scores`, `write_scores`, `read_scores`.

**Choice.** Require a 2-D `uint8` array whose only values are 0 and 1, with one row per test timestamp and one column per target channel, channels in the lightweight tuple order (`channel_41` … `channel_46`). Write it with `np.savetxt(..., fmt="%d", delimiter=",")` and no header. `run_baselines` checks this before scoring and writes `data/derived/mission1_lightweight_std5_scores.csv`.

**Alternatives.** Writing probabilities was rejected. `Experiment.scale_scores` min-max scales each column and the runner then casts to `uint8`, so a continuous column becomes a few 1s. The official `std_alg.py` uses `np.savetxt` without `fmt`, which writes `%.18e`. Integer `%d` is used here so the file is literally `0` and `1`. Both parse as the same uint8 values. A header row was rejected because the benchmark files have none.

**Upstream.** `np.savetxt` in `std_alg.py` `execute`, and `scale_scores` plus `.astype(np.uint8)` in `experiments.py`.

**Deviation.** The format string is `%d` rather than the NumPy default scientific format. Column order follows `get_valid_channels(..., sort=True)`, and the lightweight names are already sorted.

## One-command entry point

**Built.** `python -m pipeline.stage1` in `pipeline/stage1.py` `main`.

**Choice.** One command resolves the mission directory, verifies the zip when its size is complete, resamples, fits Global STD, writes the score file, runs both scoring modes, counts rare-nominal hits, runs the scorer sanity checks, and prints a CSV table of published versus recomputed F0.5. The table is also written to `results/stage1_baselines.csv`. Sanity lines go to `results/stage1_sanity.csv`. A compressed cache of the aligned arrays is written to `data/derived/mission1_lightweight_v1.npz` so a second scoring run can skip resampling. The cache is under `data/` and is not committed. Flags: `--no-download`, `--no-full-grid`, `--no-use-cache`.

**Alternatives.** A shell script of several steps was rejected because the task asks for one command from raw data to the table. Hiding the Telemanom rows was rejected because the task asks for those published numbers beside ours. Putting ours as 0.253 before measuring it was rejected.

**Upstream.** The benchmark's one-shot path is `mission1_experiments.py` inside Docker. This command keeps the preprocessing rules and the scorer, and skips Docker, TimeEval's scheduler, and the non-STD algorithms.

**Deviation.** The command unzips and, if needed, downloads. The benchmark expects the user to have placed the files already. Download is skipped when `labels.csv` is already on disk.

## Tests

**Built.** `tests/test_loader.py`, `tests/test_splits.py`, `tests/test_preprocess.py`, `tests/test_labels.py`, `tests/test_output_contract.py`, `tests/test_scorer_sanity.py`, `tests/test_global_std.py`, `tests/test_checksums.py`, `tests/test_stage1_synthetic.py`. Dependencies are pinned in `requirements.txt`: `numpy==2.1.3`, `pandas==2.2.3`, `portion==2.4.1`, `pytest==8.3.4`.

**Choice.** Unit tests use synthetic frames and a synthetic zip pickle. They do not need the dataset. They cover the loader's column and timestamp contract, duplicate timestamps, the train/test/validation boundaries, forward-fill plus annotation restore, the derivative on channels 4–11, label merging and the fully-inside event filter, rare-nominal event counts, the headerless 0/1 file, the scorer sanity cases, and Global STD's strict threshold, zero-std replacement, nominal-only mean, and the fact that a later test sample does not change an earlier alarm. `test_stage1_synthetic.py` stacks two channels through `prepare_channel`, `stack_aligned`, `predict`, `write_scores`, and `score_modes`.

**Alternatives.** A test that asserts the recomputed F0.5 equals 0.253 was not added before the measurement. Asserting it in order to go green would be the adjustment the task forbids. After a real run, a match can be locked in a test; a mismatch stays reported in the table.

**Upstream.** The sanity cases are the ones named in the stage 1 brief: all zeros, all ones, ground truth copied exactly. All ones and the exact copy are asserted against unmodified `ESAScores`. See the limits section for all zeros.

**Deviation.** Tests import the public functions directly. They do not shell out to Docker.

## Assumptions

- The published 0.253 is phase 5 of Table 23, which is the same cell as Table 16: Mission 1, lightweight channels 41–46, corrected event-wise F0.5, anomalies and rare nominal events, Global STD5 trained on all data up to 2007-01-01.
- Zenodo record 15237121 is the v2 dataset the owner asked for. The benchmark README still links the v1 DOI. v2's channel and telecommand pickles are the series to resample. The review of the plan found that v2 changes `channels.csv` (a `Categorical` column) and does not change the series files. This pipeline does not read `channels.csv` for scoring. Subsystem metrics, which would use it, are not computed.
- Label code 0 is the only nominal class. Rare events, anomalies, gaps, and invalid segments are all excluded from the STD mean, because their codes are non-zero.
- The global alarm is the right series for the rare-nominal hit count.
- Float32 narrowing without a CSV round trip is what this run scored. It matches the published figures at three decimals. A CSV round trip remains untested and was not needed to explain a mismatch.

## Known limits

- Unmodified `ESAScores.score` does not return 0 for an all-zero prediction. With no predicted events, `events_pred_ns` is empty and `np.max` raises `ValueError: zero-size array to reduction operation maximum which has no identity` inside the affiliation block. The event-wise counters above that line are 0 true positives and 0 false positives, which is an F-score of 0, but the function does not return them. `scorer_sanity_checks` reports the exception. The scorer was not edited. All ones on the synthetic series returns corrected `EW_F_0.50` of 0. An exact copy of the two ground-truth intervals returns 1.
- ESAScores does not return an uncorrected event-wise F0.5. The printed precision is the corrected one.
- Telemanom-ESA and pruned Telemanom-ESA are not rerun. Their cells say `not run`.
- Isolation forest is not fitted.
- The shared-grid shortcut for telecommands can be one step wider than `encode_telecommands` on a dense command series, and non-target channels do not contribute a restored extra stamp.
- There is no CSV float round trip before Global STD.
- Rare-event classes seen in training (Appendix C.2.5) are not in the score table.
- Mission 2 and Mission 3 are not loaded. Mission 2's anomaly counts in Table 22 disagree with a direct label count in the plan review, and this stage does not try to resolve that.
- The copied affiliation sources emit `SyntaxWarning` for invalid escape sequences on Python 3.12. The files were not edited to silence them.
- `portion==2.4.1` is what the scorer was written against. A newer `portion` can change interval bounds.

## What the run measured

Command, from the repository root, after Mission 1 was on disk:

```bash
python -m pipeline.stage1 --data-dir data
```

`verify_mission1_zip` printed that MD5 `9770ad12ed730238f37c42d5c27ab436` matches `ESA-Mission1.zip` (3776246073 bytes). `find_mission_dir` resolved `data/ESA-Mission1`. No channel or telecommand load printed a duplicate-timestamp line.

Subset grid and shared grid were the same timestamps:

- train: `2000-01-01 00:00:00` through `2007-01-01 00:00:00`, 7364161 rows
- test: `2007-01-01 00:00:00` through `2014-01-01 00:00:00`, 7364161 rows

That length is 2557 days at 30 seconds, plus the endpoint (7 years, including the leap days in 2000 and 2004). `other_series_spans` found 81 extra spans on each split (70 other channels and 11 telecommands with priority at least 3). None of them moved the first or last timestamp. The one-step telecommand expansion did not extend the grid on this archive. `validation_mask` counted 264961 training rows from `2006-10-01 00:00:00` through `2007-01-01 00:00:00` (92 days plus the endpoint).

`labels_for_scoring` kept 29 anomalies and 36 rare nominal events. Those are the Table 21 lightweight test totals.

Global STD, float32, nominal-only mean and population standard deviation:

| | channel_41 | channel_42 | channel_43 | channel_44 | channel_45 | channel_46 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mean | 0.811206 | 0.78482 | 0.772361 | 0.797265 | 0.813413 | 0.768657 |
| std | 0.00495753 | 0.00693255 | 0.0049499 | 0.00592353 | 0.00559132 | 0.00689679 |

STD5 produced 526116 alarms out of 44184966 channel-samples. STD3 produced 610722. The score file is `data/derived/mission1_lightweight_std5_scores.csv`, shape `(7364161, 6)`, dtype `uint8`. It is gitignored with the rest of `data/`.

Unmodified `ESAScores.score`:

| Baseline | Mode | EW_F_0.50 | EW_precision | EW_recall | Published F0.5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Global STD5 | combined | 0.25268680372486935 | 0.2882207712415076 | 0.16923076923076924 | 0.253 |
| Global STD5 | anomalies | 0.21136388870820877 | 0.20499124371722194 | 0.2413793103448276 | 0.211 |
| Global STD3 | combined | 0.0010811797540883684 | 0.0008653782026314122 | 0.4307692307692308 | 0.001 |
| Global STD3 | anomalies | 0.0003478250216097456 | 0.0002783224043409704 | 0.3103448275862069 | <0.001 |

The published figures are these values printed to three decimal places. 0.25268680372486935 rounds to 0.253, 0.2882207712415076 rounds to 0.288, and 0.16923076923076924 rounds to 0.169. Anomalies-only precision 0.20499124371722194 rounds to 0.205 and recall 0.2413793103448276 rounds to 0.241, which are the Table 18 figures. Nothing in the scorer or the target was changed to force a printed 0.253.

Rare-nominal events with at least one global alarm: Global STD5 hit 4 of 36, Global STD3 hit 19 of 36.

Each `score` call also prints two affiliation probability lists. Those lines are the unmodified metric. They are not the gate.

A CSV float32 round trip was not run. The direct cast already lands on the published three-decimal scores, so that check is not required to explain a mismatch. It remains an untested difference from `std_alg.py`'s `read_csv`.

`Class` is present on `anomaly_types.csv` and is not copied into the scoring table. Whether a rare-event class was seen in training (Appendix C.2.5) was not counted.
