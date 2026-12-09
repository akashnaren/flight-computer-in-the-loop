from pathlib import Path

import pandas as pd

from pipeline.load import read_series


def test_read_series_unzips_a_one_column_pickle(tmp_path: Path):
    index = pd.to_datetime(["2006-01-01 00:00:10", "2006-01-01 00:01:00"])
    frame = pd.DataFrame({"channel_41": [1.25, 2.5]}, index=index)
    path = tmp_path / "channel_41.zip"
    frame.to_pickle(path, compression="zip")

    loaded = read_series(path)

    assert list(loaded.columns) == ["value"]
    assert loaded.index.tz is None
    assert loaded["value"].tolist() == [1.25, 2.5]
    assert loaded.index.tolist() == index.tolist()


def test_read_series_keeps_the_last_duplicate_timestamp(tmp_path: Path):
    index = pd.to_datetime(["2006-01-01 00:00:00", "2006-01-01 00:00:00"])
    frame = pd.DataFrame({"channel_41": [1.0, 4.0]}, index=index)
    path = tmp_path / "channel_41.zip"
    frame.to_pickle(path, compression="zip")

    loaded = read_series(path)

    assert loaded["value"].tolist() == [4.0]
    assert len(loaded) == 1
