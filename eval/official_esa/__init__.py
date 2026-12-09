"""Official ESA-ADB scoring, copied unchanged from kplabs-pl/ESA-ADB.

Source commit tree files were taken from the default branch. ``ESA_ADB_metrics.py``
and ``utils.py`` are the benchmark copies. Affiliation metrics are the copy
shipped in that repository under ``timeeval/metrics/affiliation_based_metrics_repo``
(MIT, Alexis Huet and others). The ESA-ADB project license is MIT
(Airbus, KP Labs, Phillip Wenig, Sebastian Schmidl).
"""

from .ESA_ADB_metrics import ESAScores

__all__ = ["ESAScores"]
