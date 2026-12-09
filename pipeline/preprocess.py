"""Resample irregular ESA-ADB series with last-value hold.

This follows ``process_dataset`` in
``notebooks/data-prep/Mission1_semisupervised_prep_from_raw.py``:

* split first, then build a grid from the floored first stamp to the ceiled last
* forward-fill onto that grid and write the original first row into position 0
* if a bin holds more than one sample, its last sample is nominal, and an
  earlier sample is an anomaly or a rare event, copy that annotated row onto
  the next grid timestamp
* place every series on the shared grid and forward-fill, then back-fill

The shared grid is the min of each series' first resampled stamp and the max
of each series' last resampled stamp (``find_full_time_range``). Telecommands
with priority at or above the mission minimum extend that span. Their encoder
inserts a sample one step before the first event and one step after the last
when that neighbourhood is empty, which is the usual case for a sparse
command log, so the span used here is the original span expanded by one step.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.labels import apply_channel_labels
from pipeline.load import list_series_names, read_series, series_path
from pipeline.mission import Mission
from pipeline.splits import slice_part


def channel_number(name: str) -> int | None:
    pieces = name.split("_")
    if len(pieces) != 2 or not pieces[1].isdigit():
        return None
    return int(pieces[1])


def apply_monotonic_derivative(values: np.ndarray) -> np.ndarray:
    """First difference, with the last sample repeated so the tail difference is 0.

    The prep script uses ``np.diff(..., append=series[-1])``. On the pandas 1.5
    used by ESA-ADB, ``series[-1]`` is the last sample. Pandas 2 no longer
    treats that as a position, so the last sample is taken from the array.
    """
    if len(values) == 0:
        return values
    return np.diff(values, append=values[-1])


def restore_annotated_samples(
    resampled: pd.DataFrame,
    original: pd.DataFrame,
    rule: pd.Timedelta,
) -> pd.DataFrame:
    """Match the groupby restore loop, including an appended out-of-grid stamp.

    A bin is restored only when it has at least two samples, the last sample is
    nominal, and some sample is an anomaly or a rare event. The value written
    is the last such annotated sample. The destination is the next grid stamp,
    which pandas appends when it lies past the resampled index.
    """
    bins = original.index.floor(rule)
    codes, uniques = pd.factorize(bins, sort=False)
    counts = np.bincount(codes)
    labels = original["label"].to_numpy()
    last_pos = np.zeros(len(uniques), dtype=np.int64)
    last_pos[codes] = np.arange(len(codes))
    interesting = (counts > 1) & (labels[last_pos] == 0)
    annotated = interesting[codes] & ((labels == 1) | (labels == 2))
    if not annotated.any():
        return resampled
    chosen: dict[int, int] = {}
    for position in np.flatnonzero(annotated):
        chosen[int(codes[position])] = int(position)
    for code, position in chosen.items():
        resampled.loc[pd.Timestamp(uniques[code]) + rule] = original.iloc[position]
    return resampled


def resample_hold(frame: pd.DataFrame, rule: pd.Timedelta) -> pd.DataFrame:
    """Last-value hold of a frame that already has ``value`` and ``label`` columns."""
    if frame.empty:
        raise ValueError("cannot resample an empty series")
    first = pd.Timestamp(frame.index[0]).floor(rule)
    last = pd.Timestamp(frame.index[-1]).ceil(rule)
    grid = pd.date_range(first, last, freq=rule)
    resampled = frame.reindex(grid, method="ffill")
    resampled.iloc[0] = frame.iloc[0]
    return restore_annotated_samples(resampled, frame, rule)


def align_to_grid(frame: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    placed = frame.reindex(grid)
    placed["value"] = placed["value"].ffill().bfill()
    placed["label"] = placed["label"].ffill().bfill().astype(np.uint8)
    return placed


def grid_from_frames(frames: list[pd.DataFrame], rule: pd.Timedelta) -> pd.DatetimeIndex:
    starts = []
    ends = []
    for frame in frames:
        if len(frame) == 0:
            continue
        starts.append(frame.index[0])
        ends.append(frame.index[-1])
    if not starts:
        raise ValueError("no series contributed a time range")
    return pd.date_range(min(starts), max(ends), freq=rule)


def _span_from_index(index: pd.DatetimeIndex, rule: pd.Timedelta, expand: bool) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if len(index) == 0:
        return None
    start = pd.Timestamp(index[0])
    end = pd.Timestamp(index[-1])
    if expand:
        start = start - rule
        end = end + rule
    return start.floor(rule), end.ceil(rule)


def prepare_channel(
    raw: pd.DataFrame,
    channel: str,
    events: pd.DataFrame,
    mission: Mission,
    part: str,
) -> pd.DataFrame:
    frame = raw.copy()
    number = channel_number(channel)
    if number is not None and number in mission.monotonic_channels:
        frame["value"] = apply_monotonic_derivative(frame["value"].to_numpy())
    channel_events = events[events["Channel"] == channel]
    frame["label"] = apply_channel_labels(frame.index, channel_events)
    part_frame = slice_part(frame, part, mission.test_split)
    if part_frame.empty:
        raise ValueError(f"{channel} has no {part} samples")
    return resample_hold(part_frame, mission.resampling)


def other_series_spans(mission_dir: Path, mission: Mission, skip: set[str]) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Resampled endpoints of every series that is not in ``skip``.

    Values are discarded. Telecommand files are expanded by one resampling
    step on each side, which is the span ``encode_telecommands`` adds when the
    neighbouring step is empty.
    """
    spans = {"train": [], "test": []}
    channel_names = [name for name in list_series_names(mission_dir, "channels") if name not in skip]
    for index, name in enumerate(channel_names, start=1):
        if index == 1 or index % 10 == 0:
            print(f"span {index}/{len(channel_names)} {name}", flush=True)
        _add_spans(spans, series_path(mission_dir, "channels", name), mission, expand=False)
    telecommands = pd.read_csv(mission_dir / "telecommands.csv")
    kept = sorted(telecommands.loc[telecommands["Priority"] >= mission.telecommand_min_priority, "Telecommand"].tolist())
    for index, name in enumerate(kept, start=1):
        if index == 1 or index % 50 == 0:
            print(f"telecommand span {index}/{len(kept)} {name}", flush=True)
        path = series_path(mission_dir, "telecommands", name)
        if not path.exists():
            print(f"missing telecommand file {path.name}")
            continue
        _add_spans(spans, path, mission, expand=True)
    return spans


def _add_spans(spans: dict, path: Path, mission: Mission, expand: bool) -> None:
    frame = read_series(path)
    for part in ("train", "test"):
        part_index = slice_part(frame, part, mission.test_split).index
        span = _span_from_index(part_index, mission.resampling, expand)
        if span is not None:
            spans[part].append(span)
    del frame


def stack_aligned(
    channels: list[str],
    per_channel: dict[tuple[str, str], pd.DataFrame],
    extra_spans: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]],
    rule: pd.Timedelta,
) -> dict[str, dict]:
    """Align channels onto one grid per split and stack float32 values."""
    aligned = {}
    for part in ("train", "test"):
        frames = [per_channel[(channel, part)] for channel in channels]
        span_frames = [_span_frame(span) for span in extra_spans.get(part, [])]
        grid = grid_from_frames([*frames, *span_frames], rule)
        values = []
        labels = []
        for channel in channels:
            placed = align_to_grid(per_channel[(channel, part)], grid)
            values.append(placed["value"].to_numpy(dtype=np.float32))
            labels.append(placed["label"].to_numpy(dtype=np.uint8))
        aligned[part] = {
            "index": grid,
            "values": np.column_stack(values),
            "labels": np.column_stack(labels),
            "channels": list(channels),
        }
    return aligned


def _span_frame(span: tuple[pd.Timestamp, pd.Timestamp]) -> pd.DataFrame:
    """A two-row stand-in so ``grid_from_frames`` sees this series' endpoints."""
    start, end = span
    return pd.DataFrame({"value": [0.0, 0.0]}, index=pd.DatetimeIndex([start, end]))
