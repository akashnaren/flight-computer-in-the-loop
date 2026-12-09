"""Chronos-2 is an offline reference, not an on-board candidate.

When the package imports, one block is timed. The full test set is not
started when that block projects past the cutoff. The probe does not
read the test labels. Telemanom-ESA is scored from published weights in
``pipeline/telemanom_esa.py``, not here.
"""

from __future__ import annotations

import time

import numpy as np
import torch


CHRONOS_CONTEXT = 512
CHRONOS_HORIZON = 64
CHRONOS_HOUR_CUTOFF = 2.0


def chronos_report(n_timestamps: int) -> dict:
    """Time one Chronos-2 block, or record why that pilot did not run."""
    try:
        # Optional. A missing package must not stop the on-board detectors.
        from chronos import BaseChronosPipeline
    except ImportError:
        return {
            "status": "not_run",
            "reason": (
                "chronos-forecasting is not installed. The pilot was not given a "
                "multi-gigabyte weight download in front of the on-board detectors. "
                f"A full pass would be {int(np.ceil(n_timestamps / CHRONOS_HORIZON))} blocks "
                f"of context {CHRONOS_CONTEXT} and horizon {CHRONOS_HORIZON}."
            ),
        }
    started = time.perf_counter()
    pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    context = torch.randn(1, CHRONOS_CONTEXT)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    pipeline.predict(context, prediction_length=CHRONOS_HORIZON)
    block_seconds = time.perf_counter() - started
    blocks = int(np.ceil(n_timestamps / CHRONOS_HORIZON))
    hours = block_seconds * blocks / 3600
    if hours > CHRONOS_HOUR_CUTOFF:
        return {
            "status": "not_run",
            "reason": (
                f"Pilot block {block_seconds:.3f}s after {load_seconds:.1f}s load. "
                f"{blocks} blocks project to {hours:.2f} hours, above the "
                f"{CHRONOS_HOUR_CUTOFF:.0f} hour cutoff. The full test set was not scored. "
                "Context and horizon were fixed before the pilot."
            ),
        }
    return {
        "status": "not_run",
        "reason": (
            f"Pilot block {block_seconds:.3f}s projects to {hours:.2f} hours, "
            "inside the cutoff, but this command does not score Chronos-2 on a "
            "partial series and the full scoring path was not wired after the pilot. "
        ),
    }
