"""Corrected event-wise F0.5 without the affiliation tail.

``ESAScores.score`` finishes the corrected event-wise F0.5 before it
calls ``pr_from_events``. Affiliation does not change ``EW_F_0.50``.
The search patches that call so a chattering series is not recorded as
0 and is not left waiting on affiliation. Every number written to the
results table is scored again with the patch removed.
"""

from __future__ import annotations

import contextlib

from eval.official_esa import ESA_ADB_metrics


@contextlib.contextmanager
def eventwise_only():
    original = ESA_ADB_metrics.pr_from_events

    def _skip(_events_pred, _events_gt, _full_range):
        return {
            "individual_precision_probabilities": [0.0],
            "individual_recall_probabilities": [0.0],
        }

    ESA_ADB_metrics.pr_from_events = _skip
    try:
        yield
    finally:
        ESA_ADB_metrics.pr_from_events = original
