"""Mission parameters taken from the ESA-ADB preprocessing and experiment scripts.

Mission 1 resampling and the 84-month split are the defaults in
``notebooks/data-prep/Mission1_semisupervised_prep_from_raw.py``. The validation
date is ``validation_splits['84_months']`` in ``mission1_experiments.py``.
The lightweight channel list is ``subset_channels`` in that same file.
Channels 4 through 11 are the monotonic channels whose first difference is
taken before resampling.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Mission:
    name: str
    resampling: pd.Timedelta
    test_split: pd.Timestamp
    validation_start: pd.Timestamp
    lightweight_channels: tuple[str, ...]
    monotonic_channels: tuple[int, ...]
    telecommand_min_priority: int


MISSION1 = Mission(
    name="ESA-Mission1",
    resampling=pd.Timedelta(seconds=30),
    test_split=pd.Timestamp("2007-01-01"),
    validation_start=pd.Timestamp("2006-10-01"),
    lightweight_channels=tuple(f"channel_{i}" for i in range(41, 47)),
    monotonic_channels=tuple(range(4, 12)),
    telecommand_min_priority=3,
)

# Corrected event-wise F0.5 on Mission 1 lightweight, phase 5 (84-month train).
# DMLR Table 16 (combined) and Table 18 (anomalies only). The float is the
# published figure when it is a single number. Global STD3 anomalies-only is
# reported as <0.001.
PUBLISHED_LIGHTWEIGHT_F05 = (
    ("Global STD5", "combined", "0.253", 0.253),
    ("Telemanom-ESA", "combined", "0.178", 0.178),
    ("Telemanom-ESA-Pruned", "combined", "0.786", 0.786),
    ("Telemanom-ESA-Pruned", "anomalies", "0.968", 0.968),
    ("Global STD5", "anomalies", "0.211", 0.211),
    ("Telemanom-ESA", "anomalies", "0.090", 0.090),
    ("Global STD3", "combined", "0.001", 0.001),
    ("Global STD3", "anomalies", "<0.001", None),
)

# Zenodo record 15237121 (ESA Anomaly Dataset v2, 2025-04-17).
ZENODO_RECORD = "15237121"
ZENODO_API = "https://zenodo.org/api/records/15237121"
MISSION1_ZIP_NAME = "ESA-Mission1.zip"
MISSION1_ZIP_MD5 = "9770ad12ed730238f37c42d5c27ab436"
MISSION1_ZIP_BYTES = 3776246073
MISSION1_ZIP_URL = (
    "https://zenodo.org/api/records/15237121/files/ESA-Mission1.zip/content"
)
