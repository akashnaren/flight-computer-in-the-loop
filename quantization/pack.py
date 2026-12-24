"""Pack two signed int4 values into one byte, low nibble first."""

from __future__ import annotations

import numpy as np


def pack_int4(values: np.ndarray) -> np.ndarray:
    flat = np.asarray(values, dtype=np.int8).reshape(-1)
    if np.any(flat < -8) or np.any(flat > 7):
        raise ValueError("int4 values must lie in [-8, 7]")
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
    low = np.bitwise_and(flat[0::2].astype(np.int16), 0x0F).astype(np.uint8)
    high = np.bitwise_and(flat[1::2].astype(np.int16), 0x0F).astype(np.uint8)
    return np.bitwise_or(low, np.left_shift(high, 4)).astype(np.uint8)


def unpack_int4(packed: np.ndarray, count: int) -> np.ndarray:
    blob = np.asarray(packed, dtype=np.uint8).reshape(-1)
    low = np.bitwise_and(blob, 0x0F).astype(np.int8)
    high = np.right_shift(blob, 4).astype(np.int8)
    low = np.where(low >= 8, low - 16, low).astype(np.int8)
    high = np.where(high >= 8, high - 16, high).astype(np.int8)
    interleaved = np.empty(blob.size * 2, dtype=np.int8)
    interleaved[0::2] = low
    interleaved[1::2] = high
    if count < 0 or count > interleaved.size:
        raise ValueError(f"count {count} is outside 0..{interleaved.size}")
    return interleaved[:count]
