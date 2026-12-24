import numpy as np
import torch

from models.forecaster import CausalForecaster, NormStats, absolute_errors, fit_norm
from quantization.build import graph_from_model
from quantization.fakequant import fakequant_absolute_errors
from quantization.integer import integer_absolute_errors, integer_absolute_errors_sequence
from quantization.params import INT8_QMAX
from models.postprocess import apply_postprocess


def _tiny():
    torch.manual_seed(0)
    model = CausalForecaster(n_in=2, n_out=2, hidden=4, kernel=3, dilations=(1, 2))
    model.eval()
    rng = np.random.default_rng(0)
    values = rng.normal(loc=0.5, scale=0.05, size=(80, 2))
    labels = np.zeros((80, 2), dtype=np.uint8)
    labels[70:, 0] = 1
    norm = fit_norm(values, labels)
    fit = np.zeros(80, dtype=bool)
    fit[:60] = True
    graph = graph_from_model(model, norm, values, labels, window=9, fit_mask=fit, act_qmax=INT8_QMAX, weight_qmax=INT8_QMAX)
    return model, norm, values, graph


def test_integer_window_errors_match_sequence_when_rf_equals_window():
    _model, _norm, values, graph = _tiny()
    windowed, valid_w = integer_absolute_errors(graph, values, window=9)
    sequenced, valid_s = integer_absolute_errors_sequence(graph, values, window=9)
    assert np.array_equal(valid_w, valid_s)
    # Receptive field is 1+(3-1)*(1+2)=7, window is 9, so the last 7 samples
    # dominate. Compare only the valid tail where both have a full window.
    assert np.allclose(windowed[9:], sequenced[9:], atol=1e-6)


def test_integer_and_fakequant_forecasts_agree_on_a_short_series():
    model, _norm, values, graph = _tiny()
    integer_errors, valid = integer_absolute_errors(graph, values, window=9)
    fake_errors, fake_valid = fakequant_absolute_errors(model, graph, values, window=9)
    assert np.array_equal(valid, fake_valid)
    # Integer requantization and float fake-quant can differ by a few ulps of
    # the output scale. The forecasts themselves must stay close.
    assert np.max(np.abs(integer_errors[valid] - fake_errors[valid])) < 0.05


def test_integer_errors_are_causal():
    _model, _norm, values, graph = _tiny()
    errors, valid = integer_absolute_errors(graph, values, window=9)
    changed = values.copy()
    changed[40:] = 3.0
    changed_errors, _ = integer_absolute_errors(graph, changed, window=9)
    assert np.allclose(errors[:40], changed_errors[:40])
    assert valid[9]
    assert not valid[8]


def test_float_and_int8_share_the_error_contract():
    model, norm, values, graph = _tiny()
    float_errors, float_valid = absolute_errors(model, values, norm, window=9)
    int_errors, int_valid = integer_absolute_errors(graph, values, window=9)
    assert np.array_equal(float_valid, int_valid)
    assert float_errors.shape == int_errors.shape
    raw = ((int_errors > 0.2) & int_valid[:, None]).astype(np.uint8)
    alarms = apply_postprocess(raw, 3, 2)
    assert set(np.unique(alarms).tolist()) <= {0, 1}
