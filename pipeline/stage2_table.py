"""Rows of the stage 2 results table."""

from __future__ import annotations

from dataclasses import dataclass


RESULT_HEADER = (
    "detector,split,mode,f05,precision,recall,rare_hits,rare_total,anomalies,"
    "parameters,seed,detail,selected"
)


@dataclass
class ScoredRow:
    detector: str
    split: str
    mode: str
    f05: float | None
    precision: float | None
    recall: float | None
    rare_hits: int | None
    rare_total: int | None
    anomalies: int | None
    parameters: int | None
    seed: str
    detail: str
    selected: int


def _num(value: float | None) -> str:
    if value is None:
        return ""
    return repr(float(value))


def format_row(row: ScoredRow) -> str:
    detail = row.detail.replace(",", ";").replace("\n", " ")
    cells = [
        row.detector,
        row.split,
        row.mode,
        _num(row.f05),
        _num(row.precision),
        _num(row.recall),
        "" if row.rare_hits is None else str(row.rare_hits),
        "" if row.rare_total is None else str(row.rare_total),
        "" if row.anomalies is None else str(row.anomalies),
        "" if row.parameters is None else str(row.parameters),
        row.seed,
        detail,
        str(row.selected),
    ]
    return ",".join(cells)


def render_table(rows: list[ScoredRow]) -> str:
    return "\n".join([RESULT_HEADER, *[format_row(row) for row in rows]])
