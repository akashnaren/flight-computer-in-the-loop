from pathlib import Path

import numpy as np
import pandas as pd

from eval.contract import read_scores, write_scores
from eval.scoring import labels_for_scoring, score_modes
from models.global_std import fit_means_stds, predict
from pipeline.mission import MISSION1
from pipeline.preprocess import prepare_channel, stack_aligned
from pipeline.stage1 import format_results_table


def test_lightweight_stack_scores_and_writes_one_column_per_channel(tmp_path: Path):
    channels = ["channel_41", "channel_42"]
    index = pd.to_datetime(
        [
            "2006-09-01 00:00:00",
            "2006-11-01 00:00:15",
            "2007-01-01 00:00:00",
            "2007-02-01 00:00:10",
            "2007-02-01 00:01:00",
        ]
    )
    raw = {
        "channel_41": pd.DataFrame({"value": [0.0, 0.0, 0.0, 0.0, 50.0]}, index=index),
        "channel_42": pd.DataFrame({"value": [1.0, 1.0, 1.0, 1.0, 1.0]}, index=index),
    }
    events = pd.DataFrame(
        {
            "ID": [1],
            "Channel": ["channel_41"],
            "StartTime": [pd.Timestamp("2007-02-01 00:00:10")],
            "EndTime": [pd.Timestamp("2007-02-01 00:00:10")],
            "Category": ["Anomaly"],
        }
    )
    per_channel = {}
    for channel in channels:
        for part in ("train", "test"):
            per_channel[(channel, part)] = prepare_channel(raw[channel], channel, events, MISSION1, part)

    prepared = stack_aligned(channels, per_channel, {"train": [], "test": []}, MISSION1.resampling)
    means, stds = fit_means_stds(prepared["train"]["values"], prepared["train"]["labels"])
    scores = predict(prepared["test"]["values"], means, stds, tol=5)
    path = tmp_path / "scores.csv"
    write_scores(path, scores)
    loaded = read_scores(path)

    assert loaded.shape == (len(prepared["test"]["index"]), 2)
    assert set(np.unique(loaded).tolist()) <= {0, 1}
    assert loaded.shape[0] == len(path.read_text().splitlines())

    labels = labels_for_scoring(events, prepared["test"]["index"], channels)
    modes = score_modes(labels, prepared["test"]["index"], scores)
    assert "EW_F_0.50" in modes["combined"]
    assert "EW_F_0.50" in modes["anomalies"]

    table = format_results_table({("Global STD5", "combined"): 0.253})
    assert "Global STD5,combined,0.253,0.2530000000" in table
    assert "Telemanom-ESA,combined,0.178,not run" in table
