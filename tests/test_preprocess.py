import numpy as np
import pandas as pd

from pipeline.mission import MISSION1
from pipeline.preprocess import (
    apply_monotonic_derivative,
    channel_number,
    prepare_channel,
    resample_hold,
)


def test_monotonic_derivative_repeats_the_last_sample():
    values = np.array([10.0, 12.0, 15.0])
    assert apply_monotonic_derivative(values).tolist() == [2.0, 3.0, 0.0]
    assert channel_number("channel_5") in MISSION1.monotonic_channels
    assert channel_number("channel_41") not in MISSION1.monotonic_channels


def test_resample_hold_forward_fills_and_restores_an_annotated_sample():
    index = pd.to_datetime(
        [
            "2007-02-01 00:00:00",
            "2007-02-01 00:00:10",
            "2007-02-01 00:00:20",
        ]
    )
    frame = pd.DataFrame({"value": [1.0, 5.0, 2.0], "label": [0, 1, 0]}, index=index)

    resampled = resample_hold(frame, pd.Timedelta(seconds=30))

    assert resampled.index.tolist() == [
        pd.Timestamp("2007-02-01 00:00:00"),
        pd.Timestamp("2007-02-01 00:00:30"),
    ]
    assert resampled.loc[pd.Timestamp("2007-02-01 00:00:30"), "value"] == 5.0
    assert resampled.loc[pd.Timestamp("2007-02-01 00:00:30"), "label"] == 1


def test_prepare_channel_puts_the_split_timestamp_in_train_only():
    index = pd.to_datetime(["2006-12-31 23:59:50", "2007-01-01 00:00:00", "2007-01-01 00:00:40"])
    raw = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=index)
    events = pd.DataFrame(
        columns=["ID", "Channel", "StartTime", "EndTime", "Category"]
    )

    train = prepare_channel(raw, "channel_41", events, MISSION1, "train")
    test = prepare_channel(raw, "channel_41", events, MISSION1, "test")

    assert train.index.max() <= pd.Timestamp("2007-01-01 00:00:30")
    assert test.index.min() >= pd.Timestamp("2007-01-01 00:00:30")
    assert train["value"].iloc[0] == 1.0
    assert test["value"].iloc[-1] == 3.0
