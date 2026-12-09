import pandas as pd

from pipeline.mission import MISSION1
from pipeline.splits import slice_part, validation_mask


def _frame():
    index = pd.to_datetime(
        [
            "2006-09-30 23:59:30",
            "2006-10-01 00:00:00",
            "2007-01-01 00:00:00",
            "2007-01-01 00:00:30",
        ]
    )
    return pd.DataFrame({"value": [1, 2, 3, 4], "label": [0, 0, 0, 0]}, index=index)


def test_train_includes_the_split_timestamp_and_test_starts_after_it():
    frame = _frame()
    train = slice_part(frame, "train", MISSION1.test_split)
    test = slice_part(frame, "test", MISSION1.test_split)

    assert train.index.max() == pd.Timestamp("2007-01-01")
    assert pd.Timestamp("2007-01-01") not in test.index
    assert test.index.min() == pd.Timestamp("2007-01-01 00:00:30")


def test_validation_starts_on_2006_10_01_and_stops_at_the_test_split():
    frame = _frame()
    train = slice_part(frame, "train", MISSION1.test_split)
    mask = validation_mask(train.index, MISSION1.validation_start, MISSION1.test_split)

    assert mask.tolist() == [False, True, True]
    assert train.index[mask][0] == pd.Timestamp("2006-10-01")
