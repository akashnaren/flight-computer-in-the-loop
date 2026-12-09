import numpy as np

from eval.contract import check_scores, read_scores, write_scores
from models.iqr import IQRSpec, alarms_from_quartiles, alarms_from_rolling, fit_quartiles
from models.postprocess import apply_postprocess
from models.rolling import rolling_quartiles


def _naive_quartiles(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    low = np.empty(len(values))
    high = np.empty(len(values))
    for time in range(len(values)):
        window_values = values[max(0, time - window + 1) : time + 1]
        low[time], high[time] = np.quantile(window_values, [0.25, 0.75])
    return low, high


def test_trailing_quartiles_match_numpy_and_ignore_the_future():
    rng = np.random.default_rng(0)
    values = rng.normal(size=80)
    values[10] = values[3]
    low, high = rolling_quartiles(values, window=7)
    expected_low, expected_high = _naive_quartiles(values, window=7)
    assert np.allclose(low, expected_low)
    assert np.allclose(high, expected_high)

    changed = values.copy()
    changed[20:] = 10_000
    low_changed, high_changed = rolling_quartiles(changed, window=7)
    assert np.allclose(low[:20], low_changed[:20])
    assert np.allclose(high[:20], high_changed[:20])


def test_fit_quartiles_read_only_the_mask_and_only_nominal_rows():
    values = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [100.0, 100.0],
            [5.0, -5.0],
        ],
        dtype=np.float64,
    )
    labels = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [1, 1], [0, 0]], dtype=np.uint8)
    mask = np.array([True, True, True, True, True, False])
    fitted = fit_quartiles(values, labels, mask)
    assert fitted.q1.tolist() == [0.0, 0.0]
    assert fitted.q3.tolist() == [0.0, 0.0]

    values[5] = [1_000.0, -1_000.0]
    refit = fit_quartiles(values, labels, mask)
    assert np.array_equal(refit.q1, fitted.q1)
    assert np.array_equal(refit.q3, fitted.q3)
    assert refit.sum_q1 == fitted.sum_q1
    assert refit.sum_q3 == fitted.sum_q3


def test_rolling_alarm_does_not_change_when_the_future_changes():
    rng = np.random.default_rng(1)
    values = rng.normal(size=(40, 2))
    spec = IQRSpec(scope="per_channel", alpha=1.5, beta=1.5, window=5)
    original = alarms_from_rolling(values, spec)
    values[15:] += 50
    changed = alarms_from_rolling(values, spec)
    assert np.array_equal(original[:15], changed[:15])
    check_scores(original, len(original), 2)


def test_global_alarm_uses_frozen_fences():
    train = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    labels = np.zeros_like(train, dtype=np.uint8)
    fitted = fit_quartiles(train, labels, np.ones(len(train), dtype=bool))
    spec = IQRSpec(scope="per_channel", alpha=1.5, beta=1.5)
    test = np.array([[0.0, 1.0], [10.0, 1.0]], dtype=np.float64)
    original = alarms_from_quartiles(test, fitted, spec)
    test[1, 1] = -10
    changed = alarms_from_quartiles(test, fitted, spec)
    assert original[0].tolist() == changed[0].tolist() == [0, 0]
    assert changed[1].tolist() == [1, 1]


def test_postprocess_is_causal_and_the_file_contract_holds(tmp_path):
    alarms = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 0]], dtype=np.uint8)
    cleaned = apply_postprocess(alarms, k=3, steps=1)
    assert cleaned[:, 0].tolist() == [0, 0, 1, 1, 0]
    assert cleaned[:, 1].tolist() == [0, 0, 0, 0, 0]

    changed = alarms.copy()
    changed[-1, 0] = 1
    recleaned = apply_postprocess(changed, k=3, steps=1)
    assert np.array_equal(cleaned[:-1], recleaned[:-1])

    path = tmp_path / "scores.csv"
    write_scores(path, cleaned)
    loaded = read_scores(path)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, cleaned)
    text = path.read_text().splitlines()
    assert text[0] == "0,0"
    assert len(text) == len(cleaned)
