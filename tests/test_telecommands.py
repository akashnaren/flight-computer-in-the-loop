import numpy as np
import pandas as pd

from pipeline.telecommands import encode_telecommands


def _reference_encode(frame: pd.DataFrame, rule: pd.Timedelta) -> pd.DataFrame:
    """Literal port of ESA-ADB ``encode_telecommands`` for the oracle."""
    param_df = frame.copy()
    original_timestamps = param_df.index.copy()
    for timestamp in original_timestamps:
        timestamp_before = timestamp - rule
        if len(param_df.loc[timestamp_before:timestamp]) == 1:
            param_df.loc[timestamp_before] = 0
            param_df = param_df.sort_index()
        timestamp_after = timestamp + rule
        if len(param_df.loc[timestamp:timestamp_after]) == 1:
            param_df.loc[timestamp_after] = 0
            param_df = param_df.sort_index()
    return param_df


def test_encode_matches_the_esa_loop_and_does_not_use_a_later_command():
    rule = pd.Timedelta(seconds=30)
    index = pd.to_datetime(["2000-01-01 00:01:00", "2000-01-01 00:05:00"])
    frame = pd.DataFrame({"value": [1.0, 1.0]}, index=index)
    encoded = encode_telecommands(frame, rule)
    reference = _reference_encode(frame, rule)
    assert encoded.index.equals(reference.index)
    assert np.allclose(encoded["value"].to_numpy(), reference["value"].to_numpy())
    assert list(encoded["value"]) == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]

    shortened = frame.iloc[:1].copy()
    head = encode_telecommands(shortened, rule)
    assert head.index.equals(encoded.index[:3])
    assert np.allclose(head["value"], encoded["value"].iloc[:3])
