from eval.scoring import scorer_sanity_checks


def test_all_ones_is_near_zero_and_exact_copy_scores_one():
    sanity = scorer_sanity_checks()

    assert sanity["all_ones"]["status"] == "scored"
    assert sanity["all_ones"]["EW_F_0.50"] < 0.01
    assert sanity["exact_copy"]["EW_F_0.50"] == 1.0


def test_all_zeros_does_not_return_a_score():
    """Unmodified ESAScores raises once affiliation metrics see no predicted events."""
    sanity = scorer_sanity_checks()

    assert sanity["all_zeros"]["status"] == "error"
    assert "ValueError" in sanity["all_zeros"]["error"]
