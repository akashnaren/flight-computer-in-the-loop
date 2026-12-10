"""Priority-filtered telecommand indicators on the mission grid.

``encode_telecommands`` follows ``notebooks/data-prep/utils.py`` in
ESA-ADB: a 0 is inserted one step before a command and one step after
it when that neighbourhood would otherwise contain only the command, so
forward-fill resampling keeps the impulse. The insert uses only the
command's own timestamps.

Alignment onto the shared grid forward-fills and writes 0 in the gap
before the first command. It does not back-fill, because back-fill would
copy a later command onto earlier rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.load import read_series, series_path
from pipeline.mission import Mission
from pipeline.preprocess import resample_hold
from pipeline.splits import slice_part


def encode_telecommands(frame: pd.DataFrame, rule: pd.Timedelta) -> pd.DataFrame:
    """Insert neighbour zeros the way ESA-ADB's ``encode_telecommands`` does."""
    if frame.empty:
        return frame.copy()
    index_ns = frame.index.asi8
    rule_ns = int(rule.value)
    count_before = np.searchsorted(index_ns, index_ns, side="right") - np.searchsorted(
        index_ns, index_ns - rule_ns, side="left"
    )
    count_after = np.searchsorted(index_ns, index_ns + rule_ns, side="right") - np.searchsorted(
        index_ns, index_ns, side="left"
    )
    extra_before = index_ns[count_before == 1] - rule_ns
    extra_after = index_ns[count_after == 1] + rule_ns
    extras = np.unique(np.concatenate([extra_before, extra_after]))
    if len(extras) == 0:
        return frame.copy()
    added = pd.DataFrame({"value": np.zeros(len(extras), dtype=frame["value"].dtype)}, index=pd.to_datetime(extras))
    if "label" in frame.columns:
        added["label"] = np.uint8(0)
    combined = pd.concat([frame, added])
    combined = combined[~combined.index.duplicated(keep="first")]
    return combined.sort_index()


def priority_names(mission_dir: Path, minimum: int) -> list[str]:
    table = pd.read_csv(mission_dir / "telecommands.csv")
    kept = table.loc[table["Priority"] >= minimum, "Telecommand"]
    return sorted(kept.astype(str).tolist())


def _align(frame: pd.DataFrame, grid: pd.DatetimeIndex) -> np.ndarray:
    placed = frame.reindex(grid)
    values = placed["value"].ffill()
    return values.fillna(0).to_numpy(dtype=np.float32)


def telecommand_matrix(
    mission_dir: Path,
    mission: Mission,
    grids: dict[str, pd.DatetimeIndex],
) -> dict[str, dict]:
    """One column per telecommand at or above the mission priority.

    The two splits are encoded on the full series first, then sliced, matching
    the prep script. A missing file becomes a zero column and is named in
    the returned ``missing`` list.
    """
    names = priority_names(mission_dir, mission.telecommand_min_priority)
    columns = {part: [] for part in grids}
    missing: list[str] = []
    for name in names:
        path = series_path(mission_dir, "telecommands", name)
        if not path.exists():
            missing.append(name)
            for part, grid in grids.items():
                columns[part].append(np.zeros(len(grid), dtype=np.float32))
            continue
        raw = read_series(path)
        raw["label"] = np.uint8(0)
        encoded = encode_telecommands(raw, mission.resampling)
        for part, grid in grids.items():
            part_frame = slice_part(encoded, part, mission.test_split)
            if part_frame.empty:
                columns[part].append(np.zeros(len(grid), dtype=np.float32))
                continue
            resampled = resample_hold(part_frame, mission.resampling)
            columns[part].append(_align(resampled, grid))
        del raw
    stacked = {}
    for part, grid in grids.items():
        if columns[part]:
            values = np.column_stack(columns[part])
        else:
            values = np.zeros((len(grid), 0), dtype=np.float32)
        stacked[part] = values
    return {"names": names, "missing": missing, "values": stacked}
