"""Minimal base class for the vendored ESAScores metric.

The TimeEval ``Metric`` base class in kplabs-pl/ESA-ADB imports scikit-learn and
validates inputs inside ``__call__``. The benchmark calls ``ESAScores.score``
directly (see ``timeeval/core/experiments.py``), so that validation never runs
for this metric. This module keeps the three abstract methods ESAScores
implements and leaves ``ESA_ADB_metrics.py`` unchanged.
"""

import abc


class Metric(abc.ABC):
    @property
    @abc.abstractmethod
    def name(self) -> str:
        ...

    @abc.abstractmethod
    def score(self, y_true, y_score):
        ...

    @abc.abstractmethod
    def supports_continuous_scorings(self) -> bool:
        ...
