"""Trailing (past-only) quartiles.

The compiled helper is an order-statistic tree. It matches
``numpy.quantile`` with the default linear method on each window
``values[max(0, t - window + 1) : t + 1]``. Building the shared library
needs ``g++``. The ``.so`` is written next to this file and is gitignored.
"""

from __future__ import annotations

import ctypes
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


_LIB: ctypes.CDLL | None = None


def _library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    here = Path(__file__).resolve().parent
    source = here / "rolling_quantile.cpp"
    binary = here / "_rolling_quantile.so"
    if not binary.exists() or binary.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-o", str(binary), str(source)],
            check=True,
        )
    lib = ctypes.CDLL(str(binary))
    lib.rolling_quantile.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.rolling_quantile.restype = None
    _LIB = lib
    return lib


def _one_column(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    series = np.ascontiguousarray(values, dtype=np.float64)
    n = series.shape[0]
    low = np.empty(n, dtype=np.float64)
    high = np.empty(n, dtype=np.float64)
    if n == 0:
        return low, high
    lib = _library()
    lib.rolling_quantile(
        series.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n,
        window,
        0.25,
        0.75,
        low.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        high.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return low, high


def rolling_quartiles(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Q1 and Q3 at each time, using only samples up to that time.

    ``values`` is ``(n,)`` or ``(n, channels)``. ``window`` is the maximum
    number of samples in the trailing window, including the current sample.
    A series shorter than ``window`` uses every sample from the start.
    """
    if window < 1:
        raise ValueError(f"window must be at least 1, got {window}")
    array = np.asarray(values)
    if array.ndim == 1:
        return _one_column(array, window)
    if array.ndim != 2:
        raise ValueError(f"values ndim is {array.ndim}, expected 1 or 2")
    columns = array.shape[1]
    low = np.empty((array.shape[0], columns), dtype=np.float64)
    high = np.empty((array.shape[0], columns), dtype=np.float64)
    workers = min(columns, 4)

    def _run(index: int) -> tuple[int, np.ndarray, np.ndarray]:
        column_low, column_high = _one_column(array[:, index], window)
        return index, column_low, column_high

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, column_low, column_high in pool.map(_run, range(columns)):
            low[:, index] = column_low
            high[:, index] = column_high
    return low, high
