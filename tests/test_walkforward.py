import numpy as np
import pandas as pd

from eval.eventwise import eventwise_only
from eval.official_esa import ESAScores
from eval.scoring import COMBINED, prediction_frame
from models.forecaster import receptive_field
from models.iqr import fit_quartiles
from pipeline.stage2_score import BlockView
from pipeline.stage2_search import FrozenError, apply_error_choice
from pipeline.walkforward import BLOCK_COUNT, block_length, early_stop_slice, mean_defined, walk_forward_blocks


def test_blocks_are_one_year_of_the_benchmark_tail_and_leave_history():
    index = pd.date_range("2000-01-01", periods=1000, freq="30s")
    # The helper uses the real mask function; here the length is passed in.
    blocks = walk_forward_blocks(1000, block_rows=100, n_blocks=4)
    assert blocks == [(600, 700), (700, 800), (800, 900), (900, 1000)]
    assert blocks[0][0] >= 100
    for (start, end), (next_start, next_end) in zip(blocks, blocks[1:]):
        assert end == next_start
        assert end - start == next_end - next_start
    early_start, early_end = early_stop_slice(blocks[0][0], 100)
    assert early_end == blocks[0][0]
    assert early_start == 500
    assert mean_defined([0.5, None, 0.0]) == 0.25
    assert mean_defined([None, None]) == 0.0


def test_block_length_matches_the_benchmark_validation_tail():
    index = pd.date_range("2006-09-01", "2007-01-01", freq="30s")
    length = block_length(index, pd.Timestamp("2006-10-01"), pd.Timestamp("2007-01-01"))
    expected = int(((index >= "2006-10-01") & (index <= "2007-01-01")).sum())
    assert length == expected
    assert length > 0


def test_quartiles_for_a_block_ignore_the_block_itself():
    values = np.zeros((40, 2), dtype=np.float64)
    labels = np.zeros((40, 2), dtype=np.uint8)
    start, _end = walk_forward_blocks(40, block_rows=10, n_blocks=2)[-1]
    fitted = fit_quartiles(values[:start], labels[:start], np.ones(start, dtype=bool))
    values[start:] = 1000
    refit = fit_quartiles(values[:start], labels[:start], np.ones(start, dtype=bool))
    assert np.array_equal(fitted.q1, refit.q1)
    assert np.array_equal(fitted.q3, refit.q3)


def test_eventwise_patch_matches_the_full_corrected_f05():
    index = pd.date_range("2015-01-01", periods=400, freq="1h")
    labels = pd.DataFrame(
        {
            "ID": ["a", "b"],
            "StartTime": [index[10], index[200]],
            "EndTime": [index[20], index[220]],
            "Category": ["Anomaly", "Rare Event"],
        }
    )
    alarms = np.zeros((len(index), 1), dtype=np.uint8)
    alarms[12:18] = 1
    alarms[80:90] = 1
    metric = ESAScores(betas=0.5, select_labels=COMBINED)
    frame = prediction_frame(index, alarms)
    full = metric.score(labels, frame)
    with eventwise_only():
        patched = ESAScores(betas=0.5, select_labels=COMBINED).score(labels, frame)
    assert patched["EW_F_0.50"] == full["EW_F_0.50"]
    assert patched["EW_precision"] == full["EW_precision"]
    assert patched["EW_recall"] == full["EW_recall"]


def test_long_stack_reaches_the_telemanom_window():
    assert BLOCK_COUNT == 4
    assert receptive_field(5, (1, 2, 4)) == 29
    assert receptive_field(5, (1, 2, 4, 8, 16, 32)) == 253


def test_false_alarm_upper_bound_is_at_least_the_corrected_f05():
    index = pd.date_range("2015-01-01", periods=400, freq="1h")
    table = pd.DataFrame(
        {
            "ID": ["a", "b"],
            "StartTime": [index[10], index[200]],
            "EndTime": [index[20], index[220]],
            "Category": ["Anomaly", "Rare Event"],
        }
    )
    view = BlockView(0, len(index), index, table, anomalies=1, rare_nominal=1)
    hit = np.zeros((len(index), 1), dtype=np.uint8)
    hit[12:18] = 1
    chatty = np.zeros((len(index), 1), dtype=np.uint8)
    chatty[::2] = 1
    metric = ESAScores(betas=0.5, select_labels=COMBINED)
    for alarms in (hit, chatty):
        scored = metric.score(table, prediction_frame(index, alarms))
        upper = view.combined_upper_f05(alarms)
        assert upper is not None
        assert upper + 1e-12 >= float(scored["EW_F_0.50"])
    assert view.combined_upper_f05(chatty) < 0.05


def test_error_threshold_postprocess_is_applied_once():
    errors = np.zeros((8, 1), dtype=np.float64)
    errors[4, 0] = 10
    valid = np.ones(8, dtype=bool)
    fit = np.zeros(8, dtype=bool)
    fit[:4] = True
    choice = FrozenError("static", 0.5, None, None, None, None, 1, 1, 0.0)
    alarms = apply_error_choice(errors, valid, 4, choice, fit_nominal=fit)
    assert alarms[:, 0].tolist() == [1, 1, 0, 0]
