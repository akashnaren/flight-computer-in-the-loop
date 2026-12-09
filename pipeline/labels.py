"""Labels as the benchmark joins them before scoring.

``timeeval/core/experiments.py`` parses ``labels.csv``, drops rows outside the
test timestamps, and copies the last four columns of ``anomaly_types.csv`` onto
each label row by ``ID``. ``Mission1_semisupervised_prep_from_raw.py`` maps
``Anomaly`` to 1, ``Rare Event`` to 2, and every other category to 3.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ANOMALY = 1
RARE_EVENT = 2
OTHER_EVENT = 3


def _naive_timestamps(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Parse label times and drop the timezone, keeping the UTC clock.

    ``labels.csv`` stores ``...Z``. Channel indexes are timezone-naive. Parsing
    with ``utc=True`` accepts both, and ``tz_localize(None)`` on the values
    (not the frame index) leaves the same clock the files print.
    """
    frame = frame.copy()
    for column in columns:
        parsed = pd.to_datetime(frame[column], utc=True)
        frame[column] = parsed.dt.tz_localize(None)
    return frame


def load_labels(mission_dir: Path) -> pd.DataFrame:
    labels = pd.read_csv(mission_dir / "labels.csv")
    return _naive_timestamps(labels, ("StartTime", "EndTime"))


def load_anomaly_types(mission_dir: Path) -> pd.DataFrame:
    return pd.read_csv(mission_dir / "anomaly_types.csv")


def merge_annotations(labels: pd.DataFrame, anomaly_types: pd.DataFrame) -> pd.DataFrame:
    """Copy the last four anomaly-type columns onto labels, matched by ID."""
    merged = labels.copy()
    type_columns = list(anomaly_types.columns[-4:])
    lookup = anomaly_types.drop_duplicates("ID", keep="last").set_index("ID")
    for column in type_columns:
        merged[column] = merged["ID"].map(lookup[column])
    return merged


def label_code(category: str) -> int:
    if category == "Anomaly":
        return ANOMALY
    if category == "Rare Event":
        return RARE_EVENT
    return OTHER_EVENT


def apply_channel_labels(index: pd.DatetimeIndex, events: pd.DataFrame) -> np.ndarray:
    """Label existing samples that fall inside each event, inclusive of both ends."""
    labels = np.zeros(len(index), dtype=np.uint8)
    if events.empty:
        return labels
    series = pd.Series(labels, index=index)
    for row in events.itertuples(index=False):
        series.loc[row.StartTime : row.EndTime] = label_code(row.Category)
    return series.to_numpy(dtype=np.uint8)


def events_inside_timestamps(labels: pd.DataFrame, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Keep events fully inside the test grid, matching ``Experiments.__init__``."""
    start = timestamps.min()
    end = timestamps.max()
    inside = labels[(labels["StartTime"] >= start) & (labels["EndTime"] <= end)]
    return inside.copy()


def select_channels(labels: pd.DataFrame, channels: list[str]) -> pd.DataFrame:
    return labels[labels["Channel"].isin(channels)].copy()


def count_categories(labels: pd.DataFrame) -> dict[str, int]:
    """Count distinct event IDs for the two categories the benchmark scores."""
    counts = {}
    for category, key in (("Anomaly", "anomalies"), ("Rare Event", "rare_nominal")):
        counts[key] = int(labels.loc[labels["Category"] == category, "ID"].nunique())
    return counts


def rare_nominal_alarm_count(
    labels: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    alarm: np.ndarray,
) -> tuple[int, int]:
    """How many rare-nominal events contain at least one alarm timestamp.

    ``labels`` is already restricted to the test grid and the target channels.
    An alarm counts when its timestamp lies inside a segment, both ends inclusive.
    """
    rare = labels[labels["Category"] == "Rare Event"]
    if rare.empty:
        return 0, 0
    alarm_times = timestamps[np.asarray(alarm).astype(bool)]
    hit = 0
    total = 0
    for _, group in rare.groupby("ID", sort=False):
        total += 1
        covered = False
        for row in group.itertuples(index=False):
            if ((alarm_times >= row.StartTime) & (alarm_times <= row.EndTime)).any():
                covered = True
                break
        if covered:
            hit += 1
    return hit, total
