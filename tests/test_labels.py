import numpy as np
import pandas as pd

from pipeline.labels import (
    _naive_timestamps,
    count_categories,
    events_inside_timestamps,
    merge_annotations,
    rare_nominal_alarm_count,
)


def test_zulu_suffix_keeps_the_utc_clock_as_naive():
    frame = pd.DataFrame({"StartTime": ["2004-12-01T20:42:15.429Z"], "EndTime": ["2004-12-08T22:55:45.429Z"]})

    parsed = _naive_timestamps(frame, ("StartTime", "EndTime"))

    assert parsed["StartTime"].iloc[0] == pd.Timestamp("2004-12-01 20:42:15.429")
    assert parsed["StartTime"].dt.tz is None


def test_merge_copies_the_last_four_type_columns_by_id():
    labels = pd.DataFrame(
        {
            "ID": [1, 2],
            "Channel": ["channel_41", "channel_42"],
            "StartTime": pd.to_datetime(["2007-02-01", "2007-03-01"]),
            "EndTime": pd.to_datetime(["2007-02-02", "2007-03-02"]),
        }
    )
    types = pd.DataFrame(
        {
            "ID": [1, 2],
            "Ignored": ["no", "no"],
            "Category": ["Anomaly", "Rare Event"],
            "Dimensionality": ["Univariate", "Multivariate"],
            "Locality": ["Global", "Local"],
            "Length": ["Point", "Subsequence"],
        }
    )

    merged = merge_annotations(labels, types)

    assert merged["Category"].tolist() == ["Anomaly", "Rare Event"]
    assert "Ignored" not in merged.columns


def test_events_must_lie_fully_inside_the_test_grid():
    labels = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "Channel": ["channel_41", "channel_41", "channel_12"],
            "StartTime": pd.to_datetime(["2007-01-01", "2006-12-01", "2007-06-01"]),
            "EndTime": pd.to_datetime(["2007-01-02", "2007-02-01", "2007-06-02"]),
            "Category": ["Anomaly", "Rare Event", "Anomaly"],
        }
    )
    timestamps = pd.date_range("2007-01-01", "2007-12-31", freq="30s")

    inside = events_inside_timestamps(labels, timestamps)

    assert inside["ID"].tolist() == [1, 3]


def test_category_counts_and_rare_nominal_hits_use_event_ids():
    labels = pd.DataFrame(
        {
            "ID": [7, 7, 8, 9],
            "Channel": ["channel_41", "channel_42", "channel_41", "channel_41"],
            "StartTime": pd.to_datetime(["2007-02-01", "2007-02-01", "2007-03-01", "2007-04-01"]),
            "EndTime": pd.to_datetime(
                ["2007-02-01 00:01:00", "2007-02-01 00:01:00", "2007-03-01 01:00:00", "2007-04-02 00:00:00"]
            ),
            "Category": ["Rare Event", "Rare Event", "Anomaly", "Rare Event"],
        }
    )
    timestamps = pd.to_datetime(["2007-02-01 00:00:30", "2007-03-01 00:30:00", "2007-05-01 00:00:00"])
    alarm = np.array([1, 0, 0], dtype=np.uint8)

    assert count_categories(labels) == {"anomalies": 1, "rare_nominal": 2}
    assert rare_nominal_alarm_count(labels, timestamps, alarm) == (1, 2)
