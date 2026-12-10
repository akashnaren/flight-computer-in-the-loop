"""Chronos-2 is an offline reference. It is not an on-board candidate.

A pilot times a few past-only blocks. The full test of ``amazon/chronos-2``
was over the 2 hour cutoff. ``autogluon/chronos-2-small``, batched, was
under it, so the full test errors are computed from that checkpoint.
Context length and horizon were fixed before the pilot.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

try:
    from chronos import Chronos2Pipeline
except ImportError:  # optional; the on-board detectors must still run
    Chronos2Pipeline = None


CHRONOS_CONTEXT = 512
CHRONOS_HORIZON = 64
CHRONOS_HOUR_CUTOFF = 2.0
CHRONOS_PILOT_BLOCKS = 4
CHRONOS_BATCH = 8
FULL_ID = "amazon/chronos-2"
SMALL_ID = "autogluon/chronos-2-small"


def _pipeline(model_id: str):
    if Chronos2Pipeline is None:
        raise ImportError("chronos-forecasting is not installed")
    return Chronos2Pipeline.from_pretrained(model_id, device_map="cpu")


def _time_blocks(pipe, batch: int) -> float:
    context = torch.randn(batch, 6, CHRONOS_CONTEXT)
    pipe.predict(context, prediction_length=CHRONOS_HORIZON, context_length=CHRONOS_CONTEXT)
    started = time.perf_counter()
    repeats = 2
    for _ in range(repeats):
        pipe.predict(context, prediction_length=CHRONOS_HORIZON, context_length=CHRONOS_CONTEXT)
    return (time.perf_counter() - started) / (repeats * batch)


def _point_forecast(forecast: torch.Tensor, quantiles: np.ndarray, horizon: int) -> np.ndarray:
    """Quantile closest to 0.5. ``forecast`` is (channels, quantiles, horizon)."""
    index = int(np.argmin(np.abs(quantiles - 0.5)))
    return forecast[:, index, :horizon].numpy()


def prediction_errors(pipe, values: np.ndarray, batch_blocks: int = CHRONOS_BATCH) -> tuple[np.ndarray, np.ndarray]:
    """Absolute error of a forecast made only from samples before that block.

    Blocks do not overlap. The context for a block ending at ``origin`` is
    ``values[origin - context:origin]``, which does not include ``origin``.
    """
    values = np.asarray(values, dtype=np.float64)
    length, channels = values.shape
    errors = np.zeros((length, channels), dtype=np.float64)
    valid = np.zeros(length, dtype=bool)
    origins = list(range(CHRONOS_CONTEXT, length, CHRONOS_HORIZON))
    for start in range(0, len(origins), batch_blocks):
        chosen = origins[start:start + batch_blocks]
        context = np.stack([values[origin - CHRONOS_CONTEXT:origin].T for origin in chosen]).astype(np.float32)
        forecasts = pipe.predict(
            torch.from_numpy(context),
            prediction_length=CHRONOS_HORIZON,
            context_length=CHRONOS_CONTEXT,
        )
        quantiles = np.asarray(pipe.quantiles, dtype=np.float64)
        for origin, forecast in zip(chosen, forecasts):
            end = min(origin + CHRONOS_HORIZON, length)
            point = _point_forecast(forecast, quantiles, end - origin)
            errors[origin:end] = np.abs(values[origin:end] - point.T)
            valid[origin:end] = True
        done = start + len(chosen)
        if done == len(origins) or done % (batch_blocks * 200) == 0:
            print(f"chronos blocks {done}/{len(origins)}", flush=True)
    return errors, valid


def run_chronos(values: np.ndarray, n_test: int, cache_path: Path) -> dict:
    """Pilot both checkpoints. Score the full series only when the pilot is under the cutoff."""
    n_blocks = int(np.ceil(n_test / CHRONOS_HORIZON))
    try:
        full = _pipeline(FULL_ID)
    except Exception as exc:
        return {"status": "not_run", "reason": f"could not load {FULL_ID}: {exc}"}
    full_seconds = _time_blocks(full, batch=1)
    full_hours = full_seconds * n_blocks / 3600
    print(f"chronos pilot {FULL_ID} {full_seconds:.4f}s/block projected {full_hours:.2f}h", flush=True)
    del full
    try:
        small = _pipeline(SMALL_ID)
    except Exception as exc:
        return {
            "status": "not_run",
            "reason": (
                f"{FULL_ID} pilot {full_seconds:.4f}s/block projects to {full_hours:.2f}h, "
                f"above {CHRONOS_HOUR_CUTOFF:.0f}h. {SMALL_ID} did not load: {exc}"
            ),
        }
    small_seconds = _time_blocks(small, batch=CHRONOS_BATCH)
    small_hours = small_seconds * n_blocks / 3600
    print(f"chronos pilot {SMALL_ID} batch {CHRONOS_BATCH} {small_seconds:.4f}s/block projected {small_hours:.2f}h", flush=True)
    reason_prefix = (
        f"{FULL_ID} {full_seconds:.4f}s/block projects to {full_hours:.2f}h. "
        f"{SMALL_ID} batch {CHRONOS_BATCH} {small_seconds:.4f}s/block projects to {small_hours:.2f}h. "
        f"Cutoff {CHRONOS_HOUR_CUTOFF:.0f}h. Context {CHRONOS_CONTEXT}, horizon {CHRONOS_HORIZON}."
    )
    if small_hours > CHRONOS_HOUR_CUTOFF:
        return {"status": "not_run", "reason": reason_prefix + " Neither full test was started."}
    if cache_path.exists():
        with np.load(cache_path) as stored:
            if int(stored["n_rows"]) == len(values):
                print(f"loaded {cache_path}", flush=True)
                return {
                    "status": "ran",
                    "reason": reason_prefix + f" Full {SMALL_ID} errors were reused from cache.",
                    "errors": stored["errors"],
                    "valid": stored["valid"],
                    "model_id": SMALL_ID,
                }
    errors, valid = prediction_errors(small, values)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, errors=errors, valid=valid, n_rows=np.int64(len(values)))
    return {
        "status": "ran",
        "reason": reason_prefix + f" Full {SMALL_ID} test was scored. It is not an on-board candidate.",
        "errors": errors,
        "valid": valid,
        "model_id": SMALL_ID,
    }
