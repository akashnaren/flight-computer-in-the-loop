"""Call the vendored ESAScores metric the way the benchmark does.

The global alarm is the max across target channels, stored as uint8 beside the
test timestamps. ``ESAScores.score`` receives the label table with ``Channel``
removed and that two-column prediction frame. Combined mode selects categories
``Rare Event`` and ``Anomaly``. Anomalies-only mode selects ``Anomaly``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eval.official_esa import ESAScores
from pipeline.labels import count_categories, events_inside_timestamps, rare_nominal_alarm_count, select_channels


COMBINED = {"Category": ["Rare Event", "Anomaly"]}
ANOMALIES_ONLY = {"Category": ["Anomaly"]}


def prediction_frame(timestamps: pd.DatetimeIndex, scores: np.ndarray) -> pd.DataFrame:
    global_alarm = np.asarray(scores).max(axis=1).astype(np.uint8)
    return pd.DataFrame({"Timestamp": timestamps, "Score": global_alarm})


def score_modes(labels: pd.DataFrame, timestamps: pd.DatetimeIndex, scores: np.ndarray) -> dict[str, dict]:
    """Score combined and anomalies-only. Labels still include every category."""
    predictions = prediction_frame(timestamps, scores)
    y_true = labels.drop(columns=["Channel"])
    results = {}
    for mode, selected in (("combined", COMBINED), ("anomalies", ANOMALIES_ONLY)):
        metric = ESAScores(betas=0.5, select_labels=selected)
        scored = metric.score(y_true, predictions)
        results[mode] = {key: _plain(value) for key, value in scored.items()}
        results[mode]["name"] = metric.name
    return results


def labels_for_scoring(labels: pd.DataFrame, timestamps: pd.DatetimeIndex, channels: list[str]) -> pd.DataFrame:
    inside = events_inside_timestamps(labels, timestamps)
    return select_channels(inside, channels)


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            return float(value)
    return value


def scorer_sanity_checks() -> dict[str, dict]:
    """Synthetic checks against unmodified ESAScores.

    All-ones predictions drive the time correction to zero, so the corrected
    F0.5 is 0. Copying each ground-truth interval as a half-open run of alarms
    that ends on the event's end timestamp scores 1. An all-zero prediction
    has no predicted events; the affiliation block in ``ESAScores.score`` then
    calls ``np.max`` on an empty list and raises. That path is reported as an
    error. The event-wise counters above that call are a true-positive count
    of 0 and a false-positive count of 0, which is an F-score of 0, but the
    function does not return them.
    """
    index = pd.date_range("2015-01-01", periods=1000, freq="1h")
    labels = pd.DataFrame(
        {
            "ID": ["a", "b"],
            "Channel": ["channel_41", "channel_41"],
            "StartTime": [index[10], index[400]],
            "EndTime": [index[12], index[450]],
            "Category": ["Anomaly", "Rare Event"],
        }
    )
    metric = ESAScores(betas=0.5, select_labels=COMBINED)
    y_true = labels.drop(columns=["Channel"])

    zeros = prediction_frame(index, np.zeros((len(index), 1), dtype=np.uint8))
    try:
        scored = metric.score(y_true, zeros)
        zero_result = {"status": "scored", "EW_F_0.50": _plain(scored["EW_F_0.50"])}
    except Exception as exc:
        zero_result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    ones = prediction_frame(index, np.ones((len(index), 1), dtype=np.uint8))
    ones_score = metric.score(y_true, ones)

    copied = np.zeros(len(index), dtype=np.uint8)
    for start, end in zip(labels["StartTime"], labels["EndTime"]):
        copied[(index >= start) & (index < end)] = 1
    copy_score = metric.score(y_true, prediction_frame(index, copied.reshape(-1, 1)))

    return {
        "all_zeros": zero_result,
        "all_ones": {"status": "scored", "EW_F_0.50": _plain(ones_score["EW_F_0.50"])},
        "exact_copy": {"status": "scored", "EW_F_0.50": _plain(copy_score["EW_F_0.50"])},
    }


def summarize_events(labels: pd.DataFrame, timestamps: pd.DatetimeIndex, scores: np.ndarray) -> dict:
    counts = count_categories(labels)
    alarm = np.asarray(scores).max(axis=1).astype(np.uint8)
    hit, total = rare_nominal_alarm_count(labels, timestamps, alarm)
    return {
        "anomalies": counts["anomalies"],
        "rare_nominal": counts["rare_nominal"],
        "rare_nominal_with_alarm": hit,
        "rare_nominal_total": total,
    }
