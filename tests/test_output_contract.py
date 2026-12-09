from pathlib import Path

import numpy as np
import pytest

from eval.contract import check_scores, read_scores, write_scores


def test_binary_scores_round_trip_without_a_header(tmp_path: Path):
    scores = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)
    path = tmp_path / "scores.csv"

    write_scores(path, scores)
    text = path.read_text().splitlines()

    assert text == ["0,1,0", "1,0,1"]
    assert read_scores(path).tolist() == scores.tolist()


def test_contract_rejects_a_continuous_column():
    scores = np.array([[0.2], [0.8]], dtype=np.float32)
    with pytest.raises(ValueError, match="uint8"):
        check_scores(scores, 2, 1)


def test_contract_rejects_a_short_file():
    scores = np.zeros((3, 6), dtype=np.uint8)
    with pytest.raises(ValueError, match="shape"):
        check_scores(scores, 4, 6)
