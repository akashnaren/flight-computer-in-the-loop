import pytest

from models.selection import Candidate, choose_candidate


def test_validation_score_picks_the_candidate_and_chronos_stays_out():
    chronos = Candidate(name="chronos-2", val_f05=0.99, parameters=120_000_000, on_board=False)
    iqr = Candidate(name="trailing_iqr", val_f05=0.40, parameters=0, on_board=True)
    tcn = Candidate(name="tcn", val_f05=0.35, parameters=3190, on_board=True)
    weaker = Candidate(name="tcn_tc", val_f05=0.10, parameters=4000, on_board=True)
    chosen = choose_candidate([chronos, tcn, weaker, iqr])
    assert chosen.name == "trailing_iqr"


def test_ties_prefer_fewer_parameters_then_the_name():
    larger = Candidate(name="aaa", val_f05=0.2, parameters=10, on_board=True)
    smaller_later_name = Candidate(name="zzz", val_f05=0.2, parameters=3, on_board=True)
    smaller_early_name = Candidate(name="mmm", val_f05=0.2, parameters=3, on_board=True)
    chosen = choose_candidate([larger, smaller_later_name, smaller_early_name])
    assert chosen.name == "mmm"


def test_an_empty_pool_is_an_error():
    with pytest.raises(ValueError):
        choose_candidate([Candidate(name="chronos-2", val_f05=1.0, parameters=1, on_board=False)])
