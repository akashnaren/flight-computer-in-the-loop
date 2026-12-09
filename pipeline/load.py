"""Load one ESA-ADB channel or telecommand file.

Each series is a zip-compressed pickled pandas object with a timestamp index
and one value column, as read by ``pd.read_pickle`` in
``Mission1_semisupervised_prep_from_raw.py``.
"""

from pathlib import Path

import pandas as pd


def read_series(path: Path) -> pd.DataFrame:
    """Return a frame with a naive DatetimeIndex and a single ``value`` column."""
    loaded = pd.read_pickle(path)
    if isinstance(loaded, pd.Series):
        frame = loaded.to_frame()
    else:
        frame = loaded
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path} pickled a {type(loaded).__name__}, expected a DataFrame")
    if frame.shape[1] != 1:
        raise ValueError(f"{path} has {frame.shape[1]} columns, expected 1")

    frame = frame.copy()
    frame.columns = ["value"]
    if not isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index)
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("UTC").tz_localize(None)
    frame.index.name = None
    if frame.index.has_duplicates:
        duplicates = int(frame.index.duplicated().sum())
        print(f"{path.name}: {duplicates} duplicate timestamps, keeping the last")
        frame = frame[~frame.index.duplicated(keep="last")]
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    return frame


def series_path(mission_dir: Path, kind: str, name: str) -> Path:
    return mission_dir / kind / f"{name}.zip"


def list_series_names(mission_dir: Path, kind: str) -> list[str]:
    folder = mission_dir / kind
    names = sorted(path.name[: -len(".zip")] for path in folder.glob("*.zip"))
    return names
