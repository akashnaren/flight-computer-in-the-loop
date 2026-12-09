"""Global STD, copied from TimeEval-algorithms/std/std_alg.py.

Means and standard deviations are computed on training samples whose label is
0. A test sample is an alarm when it lies strictly outside mean ± tol * std.
A zero standard deviation is replaced with 1. ``tol`` 5 is Global STD5 and
``tol`` 3 is Global STD3. The decision uses only the current sample and the
training statistics.
"""

import numpy as np


def fit_means_stds(values: np.ndarray, labels: np.ndarray) -> tuple[list, np.ndarray]:
    values = np.asarray(values, dtype=np.float32)
    labels = np.asarray(labels)
    means = [np.mean(values[:, i][labels[:, i] == 0]) for i in range(values.shape[1])]
    stds = [np.std(values[:, i][labels[:, i] == 0]) for i in range(values.shape[1])]
    stds = np.where(np.asarray(stds) == 0, 1, stds)
    return means, stds


def predict(values: np.ndarray, means, stds, tol: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    scores = (values > means + tol * stds) | (values < means - tol * stds)
    return scores.astype(np.uint8)
