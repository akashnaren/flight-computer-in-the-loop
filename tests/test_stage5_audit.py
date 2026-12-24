from pathlib import Path

import numpy as np

from eval.contract import write_scores
from pipeline.stage2 import GATE_COMBINED
from pipeline.stage5 import (
    CHANNEL_ORDER,
    TEST_ROWS,
    check_stage_tables,
    sha256_file,
    submission_issues,
)


ROOT = Path(__file__).resolve().parents[1]


def test_committed_stage_tables_agree_on_the_gate():
    found = check_stage_tables(ROOT / "results")
    assert found["stage2_results.csv"] == repr(GATE_COMBINED)
    assert found["stage3_results.csv"] == repr(GATE_COMBINED)
    assert found["stage4_results.csv"] == repr(GATE_COMBINED)


def test_submission_checker_accepts_a_headerless_binary_file(tmp_path: Path):
    scores = np.zeros((4, 6), dtype=np.uint8)
    scores[1, 0] = 1
    path = tmp_path / "scores.csv"
    write_scores(path, scores)
    issues = submission_issues(path, 4, 6, CHANNEL_ORDER)
    assert issues == []
    digest = sha256_file(path)
    assert len(digest) == 64
    assert digest == sha256_file(path)


def test_submission_checker_rejects_a_header_and_wrong_channel_order(tmp_path: Path):
    path = tmp_path / "scores.csv"
    path.write_text("id,is_anomaly\n0,1\n")
    issues = submission_issues(path, 1, 6, ("channel_46",) + CHANNEL_ORDER[1:])
    assert any("channel order" in issue for issue in issues)
    assert any("header" in issue or "shape" in issue or "uint8" in issue for issue in issues)


def test_submission_checker_rejects_an_all_zero_file(tmp_path: Path):
    scores = np.zeros((3, 6), dtype=np.uint8)
    path = tmp_path / "scores.csv"
    write_scores(path, scores)
    issues = submission_issues(path, 3, 6, CHANNEL_ORDER)
    assert "alarm count is 0" in issues


def test_mission_test_length_matches_the_stage_records():
    assert TEST_ROWS == 7364161
    assert CHANNEL_ORDER == tuple(f"channel_{i}" for i in range(41, 47))
