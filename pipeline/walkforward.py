"""Walk-forward blocks inside the training period.

The block length is the benchmark validation tail (2006-10-01 through
2007-01-01). ``BLOCK_COUNT`` is 4: the last four of those blocks, one
year of non-overlapping holdouts ending at the test split. One year is
the shortest span that includes each season once. The count was fixed
from the training calendar before any test score of this revision.
Each block keeps at least one earlier block as history, so the first
fit is not empty.

A block is scored only with fences, thresholds, and weights fit on rows
strictly before that block. The mean corrected event-wise F0.5 is taken
over blocks that contain at least one event of the mode being scored.
A block with nothing to detect is reported and left out of the mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.splits import validation_mask


BLOCK_COUNT = 4


def block_length(index: pd.DatetimeIndex, validation_start: pd.Timestamp, test_split: pd.Timestamp) -> int:
    length = int(validation_mask(index, validation_start, test_split).sum())
    if length <= 0:
        raise ValueError("benchmark validation tail is empty")
    return length


def walk_forward_blocks(n_rows: int, block_rows: int, n_blocks: int = BLOCK_COUNT) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` ranges, oldest first, the last one ending at ``n_rows``."""
    if block_rows <= 0 or n_blocks <= 0:
        raise ValueError("block length and count must be positive")
    if n_rows < block_rows * (n_blocks + 1):
        raise ValueError(
            f"{n_rows} rows cannot hold {n_blocks} blocks of {block_rows} plus one history block"
        )
    end = n_rows
    blocks: list[tuple[int, int]] = []
    for _ in range(n_blocks):
        start = end - block_rows
        blocks.append((start, end))
        end = start
    if blocks[-1][0] < block_rows:
        raise ValueError("the first holdout does not leave a full history block")
    blocks.reverse()
    return blocks


def early_stop_slice(block_start: int, block_rows: int) -> tuple[int, int]:
    """The history block immediately before a holdout. It is not part of the holdout."""
    if block_start < block_rows:
        raise ValueError("no full block of history before this holdout")
    return block_start - block_rows, block_start


def mean_defined(scores: list[float | None]) -> float:
    """Mean of blocks that had events. ``None`` means there was nothing to detect."""
    used = [score for score in scores if score is not None]
    if not used:
        return 0.0
    return float(np.mean(np.asarray(used, dtype=np.float64)))
