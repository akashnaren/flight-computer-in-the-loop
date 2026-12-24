import numpy as np
import torch

from models.forecaster import CausalForecaster, fit_norm
from quantization.calibrate import collect_peaks, nominal_window_times


def test_calibration_ignores_annotated_and_masked_rows():
    labels = np.zeros((30, 2), dtype=np.uint8)
    labels[10, 0] = 1
    fit = np.zeros(30, dtype=bool)
    fit[:20] = True
    times = nominal_window_times(labels, window=4, fit_mask=fit, limit=100, seed=0)
    assert 10 not in times.tolist()
    assert all(t < 20 for t in times.tolist())
    assert all(t >= 4 for t in times.tolist())


def test_peaks_are_positive_on_a_random_net():
    torch.manual_seed(0)
    model = CausalForecaster(n_in=2, n_out=2, hidden=4, kernel=3, dilations=(1,))
    rng = np.random.default_rng(1)
    values = rng.normal(size=(40, 2))
    labels = np.zeros((40, 2), dtype=np.uint8)
    norm = fit_norm(values, labels)
    fit = np.ones(40, dtype=bool)
    peaks = collect_peaks(model, values, labels, norm, window=6, fit_mask=fit, limit=20, seed=0)
    assert peaks["n_windows"] == 20
    assert peaks["input"] > 0
    assert peaks["layer0"] > 0
    assert peaks["head"] > 0
