import numpy as np
import torch

from models.error_threshold import static_quantile_alarms
from models.telemanom import WINDOW, TelemanomESA, keras_parameter_count, prediction_errors


def test_one_step_error_is_causal_and_has_the_published_width():
    torch.manual_seed(0)
    model = TelemanomESA()
    model.eval()
    assert keras_parameter_count(model) == 84220
    values = np.linspace(0.0, 1.0, WINDOW + 40, dtype=np.float64).reshape(-1, 1)
    values = np.repeat(values, 6, axis=1)
    means = np.zeros(6)
    stds = np.ones(6)
    errors, valid = prediction_errors(model, values, means, stds, batch_size=16)
    assert errors.shape == values.shape
    assert valid.tolist() == [False] * WINDOW + [True] * 40
    assert np.all(errors[:WINDOW] == 0)

    changed = values.copy()
    cut = WINDOW + 20
    changed[cut:] += 3.0
    changed_errors, changed_valid = prediction_errors(model, changed, means, stds, batch_size=16)
    assert np.allclose(errors[:cut], changed_errors[:cut])
    assert np.array_equal(valid[:cut], changed_valid[:cut])
    assert not np.allclose(errors[cut], changed_errors[cut])


def test_static_error_threshold_ignores_rows_outside_the_fit_mask():
    errors = np.zeros((6, 1), dtype=np.float64)
    errors[4, 0] = 10.0
    valid = np.ones(6, dtype=bool)
    fit = np.array([True, True, True, True, False, False])
    alarms = static_quantile_alarms(errors, valid, fit, quantile=1.0)
    assert alarms[4, 0] == 1
    assert alarms[:4, 0].tolist() == [0, 0, 0, 0]

    leaked = fit.copy()
    leaked[4] = True
    leaked_alarms = static_quantile_alarms(errors, valid, leaked, quantile=1.0)
    assert leaked_alarms[4, 0] == 0
