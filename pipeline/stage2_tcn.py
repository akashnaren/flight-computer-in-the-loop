"""Train one small TCN per walk-forward block.

Early stopping watches mean squared error on the history block just
before the holdout. The holdout itself is not in the loss and not in
the gradient. Annotated anomalies in the fit rows are kept. Each epoch
draws a fixed number of windows so every block gets the same update
budget. The cap is 40 epochs and patience is 4. A 20-epoch cap was not
enough: the first short-network block was still setting a new best
validation MSE at epoch 19. The cap was raised before any test score.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from models.forecaster import CausalForecaster, NormStats, absolute_errors, parameter_count, train_forecaster
from pipeline.stage2_search import ERROR_WINDOWS, FrozenError
from pipeline.walkforward import early_stop_slice


SEEDS = (0, 1, 2)
HIDDEN = 16
KERNEL = 5
BATCH = 512
MAX_EPOCHS = 40
PATIENCE = 4
STEPS_PER_EPOCH = 2048
LR = 1e-3
CONFIGS = (
    {"name": "tcn_w64", "window": 64, "dilations": (1, 2, 4)},
    {"name": "tcn_w253", "window": 253, "dilations": (1, 2, 4, 8, 16, 32)},
)


def _masks(n_rows: int, block_start: int, block_rows: int, window: int) -> tuple[np.ndarray, np.ndarray]:
    early_start, early_end = early_stop_slice(block_start, block_rows)
    if early_start <= window:
        raise ValueError("early-stopping block leaves no training window")
    fit = np.zeros(n_rows, dtype=bool)
    fit[window:early_start] = True
    watched = np.zeros(n_rows, dtype=bool)
    watched[early_start:early_end] = True
    return fit, watched


def load_or_train(
    path: Path,
    values: np.ndarray,
    labels: np.ndarray,
    block_start: int,
    block_rows: int,
    n_targets: int,
    seed: int,
    window: int,
    dilations: tuple[int, ...],
) -> tuple[CausalForecaster, NormStats, int, float]:
    norm_path = path.with_suffix(".npz")
    if path.exists() and norm_path.exists():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = CausalForecaster(blob["n_in"], blob["n_out"], blob["hidden"], blob["kernel"], tuple(blob["dilations"]))
        model.load_state_dict(blob["state"])
        model.eval()
        with np.load(norm_path) as stored:
            norm = NormStats(mean=stored["mean"].copy(), std=stored["std"].copy())
            epochs = int(stored["epochs"][0])
            best_mse = float(stored["val_mse"][0])
        print(f"loaded {path} epochs {epochs} val_mse {best_mse:.6g}", flush=True)
        return model, norm, epochs, best_mse
    fit, watched = _masks(len(values), block_start, block_rows, window)
    model, norm, history = train_forecaster(
        values,
        labels,
        fit,
        watched,
        n_targets=n_targets,
        seed=seed,
        window=window,
        hidden=HIDDEN,
        kernel=KERNEL,
        dilations=dilations,
        batch_size=BATCH,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        lr=LR,
        max_steps_per_epoch=STEPS_PER_EPOCH,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": model.state_dict(),
            "n_in": model.n_in,
            "n_out": model.n_out,
            "hidden": HIDDEN,
            "kernel": KERNEL,
            "dilations": dilations,
        },
        path,
    )
    np.savez(
        norm_path,
        mean=norm.mean,
        std=norm.std,
        epochs=np.array([history.epochs]),
        val_mse=np.array([history.best_val_mse]),
        steps=np.array([history.steps_per_epoch]),
    )
    print(
        f"trained {path.name} epochs {history.epochs} steps {history.steps_per_epoch} "
        f"val_mse {history.best_val_mse:.6g} params {parameter_count(model)}",
        flush=True,
    )
    return model, norm, history.epochs, history.best_val_mse


def block_errors(model, norm, values, labels, start: int, end: int, window: int):
    """Errors on a prefix plus ``[start, end)``. The prefix is not the holdout."""
    history = max(ERROR_WINDOWS)
    origin = max(0, start - history - window)
    errors, valid = absolute_errors(model, values[origin:end], norm, window)
    nominal = np.zeros(len(errors), dtype=bool)
    history_labels = labels[origin:start]
    nominal[: len(history_labels)] = np.all(history_labels == 0, axis=1)
    nominal &= valid
    return errors, valid, nominal


def cached_series_errors(path: Path, model, norm, values: np.ndarray, window: int):
    """One-step errors for a whole series, reused when the file matches the length."""
    if path.exists():
        with np.load(path) as stored:
            if int(stored["n_rows"]) == len(values) and int(stored["window"]) == window:
                print(f"loaded {path}", flush=True)
                return stored["errors"].copy(), stored["valid"].copy()
    errors, valid = absolute_errors(model, values, norm, window, batch_size=8192)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, errors=errors, valid=valid, n_rows=np.int64(len(values)), window=np.int64(window))
    return errors, valid


def save_choice(path: Path, choice: FrozenError) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(choice), indent=2, sort_keys=True) + "\n")


def load_choice(path: Path) -> FrozenError:
    return FrozenError(**json.loads(path.read_text()))
