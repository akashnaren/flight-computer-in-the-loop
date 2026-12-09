"""Train, validation, and test boundaries for Mission 1.

The preprocessing script keeps training rows with ``index <= split_at`` and
test rows with ``index > test_data_split``. For the 84-month dataset both
dates are 2007-01-01. Telemanom and DC-VAE then cut validation at
2006-10-01: samples at that timestamp and later, up to the test split, are
the validation tail. Global STD does not use that cut. It fits on the whole
training series.
"""

import numpy as np
import pandas as pd


def slice_part(frame: pd.DataFrame, part: str, test_split: pd.Timestamp) -> pd.DataFrame:
    if part == "train":
        return frame.loc[frame.index <= test_split].copy()
    if part == "test":
        return frame.loc[frame.index > test_split].copy()
    raise ValueError(f"unknown split {part!r}")


def validation_mask(
    index: pd.DatetimeIndex,
    validation_start: pd.Timestamp,
    test_split: pd.Timestamp,
) -> np.ndarray:
    return np.asarray((index >= validation_start) & (index <= test_split))
