import numpy as np
import torch

from models.forecaster import CausalForecaster, absolute_errors, fit_norm, parameter_count


def test_sequence_output_ignores_future_steps_and_reports_its_width():
    torch.manual_seed(0)
    model = CausalForecaster(n_in=3, n_out=2, hidden=8, kernel=3, dilations=(1, 2))
    series = torch.randn(4, 12, 3)
    original = model.forward_sequence(series)
    assert original.shape == (4, 12, 2)
    changed = series.clone()
    changed[:, 6:] = 100
    altered = model.forward_sequence(changed)
    assert torch.allclose(original[:, :6], altered[:, :6])
    assert parameter_count(model) == sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count(model) > 0


def test_next_step_error_shape_and_causality():
    torch.manual_seed(1)
    model = CausalForecaster(n_in=2, n_out=2, hidden=4, kernel=3, dilations=(1,))
    with torch.no_grad():
        model.head.weight.fill_(1.0)
        model.head.bias.zero_()
    values = np.linspace(0, 1, 30, dtype=np.float64).reshape(15, 2).copy()
    norm = fit_norm(values, np.zeros((15, 2), dtype=np.uint8))
    errors, valid = absolute_errors(model, values, norm, window=4)
    assert errors.shape == (15, 2)
    assert valid.tolist() == [False] * 4 + [True] * 11
    assert np.all(errors[:4] == 0)

    changed = values.copy()
    changed[10:] = 5
    changed_errors, _valid = absolute_errors(model, changed, norm, window=4)
    assert np.allclose(errors[:10], changed_errors[:10])
    assert not np.allclose(errors[10], changed_errors[10])


def test_one_training_step_keeps_target_width():
    from models.forecaster import train_forecaster

    rng = np.random.default_rng(0)
    values = rng.normal(size=(80, 3))
    labels = np.zeros((80, 2), dtype=np.uint8)
    labels[70:, 0] = 1
    fit = np.zeros(80, dtype=bool)
    fit[:60] = True
    val = np.zeros(80, dtype=bool)
    val[60:] = True
    model, norm, history = train_forecaster(
        values,
        labels,
        fit,
        val,
        n_targets=2,
        seed=0,
        window=8,
        hidden=4,
        kernel=3,
        dilations=(1,),
        batch_size=8,
        max_epochs=1,
        patience=1,
        val_points=10,
    )
    assert model.n_out == 2
    assert model.n_in == 3
    assert norm.mean.shape == (3,)
    assert history.epochs == 1
    errors, valid = absolute_errors(model, values, norm, window=8)
    assert errors.shape == (80, 2)
    assert valid[8]
    assert not valid[7]
