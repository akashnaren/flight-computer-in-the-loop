"""Pick the stage 2 candidate from validation scores only.

The pool is every on-board detector that was actually run. Chronos-2 is
off-board and stays out. The winner is the highest validation combined
corrected event-wise F0.5. A tie goes to fewer parameters, then to the
name in ascending order. Test scores are not a field on the candidate,
so they cannot break a tie.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    name: str
    val_f05: float
    parameters: int
    on_board: bool
    neural: bool = False


def choose_candidate(candidates: list[Candidate]) -> Candidate:
    pool = [candidate for candidate in candidates if candidate.on_board]
    if not pool:
        raise ValueError("no on-board candidate")
    pool.sort(key=lambda candidate: (-candidate.val_f05, candidate.parameters, candidate.name))
    return pool[0]


def choose_neural(candidates: list[Candidate]) -> Candidate:
    """Best on-board neural model by the same rule. Stage 3 quantizes this one."""
    return choose_candidate([candidate for candidate in candidates if candidate.neural])
