"""Score one walk-forward block or the official test split.

Search calls use the event-wise patch. Reported rows call unmodified
``ESAScores.score``, affiliation included.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from eval.eventwise import eventwise_only
from eval.official_esa import ESAScores
from eval.scoring import ANOMALIES_ONLY, COMBINED, labels_for_scoring, prediction_frame, summarize_events
from pipeline.labels import count_categories
from pipeline.stage2_table import ScoredRow


@dataclass
class BlockView:
    start: int
    end: int
    index: pd.DatetimeIndex
    table: pd.DataFrame
    anomalies: int
    rare_nominal: int

    @property
    def label(self) -> str:
        return f"block:{self.index[0].date().isoformat()}"

    def has_combined(self) -> bool:
        return self.anomalies + self.rare_nominal > 0

    def has_anomalies(self) -> bool:
        return self.anomalies > 0

    def combined_upper_f05(self, alarms: np.ndarray) -> float | None:
        """Largest corrected F0.5 this block can have, from false-alarm runs.

        A predicted run that misses every annotated interval is a false
        positive. True positives cannot exceed the number of combined
        events, and the F0.5 weight is largest at recall 1. The real
        score is at most this number, so a search can skip a fence that
        is already below the best exact score.
        """
        n_gt = self.anomalies + self.rare_nominal
        if n_gt == 0:
            return None
        alarm = np.asarray(alarms).max(axis=1).astype(np.int8)
        changes = np.diff(alarm, prepend=np.int8(0), append=np.int8(0))
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        if len(starts) == 0:
            return 1.0
        if not hasattr(self, "_gt_starts"):
            self._gt_starts = self.table["StartTime"].to_numpy()
            self._gt_ends = self.table["EndTime"].to_numpy()
        run_start = self.index[starts].to_numpy()
        run_end = self.index[ends - 1].to_numpy()
        overlaps = np.zeros(len(starts), dtype=bool)
        for gt_start, gt_end in zip(self._gt_starts, self._gt_ends):
            overlaps |= (run_start <= gt_end) & (run_end >= gt_start)
        n_outside = int((~overlaps).sum())
        precision = 1.0 if n_outside == 0 else n_gt / (n_gt + n_outside)
        return (1.25 * precision) / (0.25 * precision + 1.0)


def build_blocks(labels: pd.DataFrame, index: pd.DatetimeIndex, channels: list[str], blocks: list[tuple[int, int]]) -> list[BlockView]:
    views = []
    for start, end in blocks:
        sl = index[start:end]
        table = labels_for_scoring(labels, sl, channels)
        counts = count_categories(table)
        views.append(
            BlockView(
                start=start,
                end=end,
                index=sl,
                table=table,
                anomalies=counts["anomalies"],
                rare_nominal=counts["rare_nominal"],
            )
        )
    return views


def _score_table(table: pd.DataFrame, index: pd.DatetimeIndex, alarms: np.ndarray, selected: dict, log_path, full: bool) -> float:
    predictions = prediction_frame(index, alarms)
    metric = ESAScores(betas=0.5, select_labels=selected)
    context = contextlib.nullcontext() if full else eventwise_only()
    with context:
        with log_path.open("a") as handle, contextlib.redirect_stdout(handle):
            try:
                scored = metric.score(table.drop(columns=["Channel"]), predictions)
            except ValueError as exc:
                if "zero-size array" not in str(exc):
                    raise
                return 0.0
    return float(scored["EW_F_0.50"])


def combined_f05(block: BlockView, alarms: np.ndarray, log_path, full: bool = False) -> float | None:
    if not block.has_combined():
        return None
    return _score_table(block.table, block.index, alarms, COMBINED, log_path, full)


def _one_mode(table, index, alarms, selected, log_path) -> tuple[float, float | None, float | None, str]:
    predictions = prediction_frame(index, alarms)
    metric = ESAScores(betas=0.5, select_labels=selected)
    with log_path.open("a") as handle, contextlib.redirect_stdout(handle):
        try:
            scored = metric.score(table.drop(columns=["Channel"]), predictions)
        except ValueError as exc:
            if "zero-size array" not in str(exc):
                raise
            return 0.0, None, None, "no_predicted_events"
    return float(scored["EW_F_0.50"]), float(scored["EW_precision"]), float(scored["EW_recall"]), ""


def rows_for_alarms(
    detector: str,
    split: str,
    table: pd.DataFrame,
    index: pd.DatetimeIndex,
    alarms: np.ndarray,
    parameters: int,
    seed: str,
    detail: str,
    log_path,
    combined_events: bool = True,
    anomaly_events: bool = True,
) -> list[ScoredRow]:
    """Unmodified ESAScores for both modes, plus the rare-nominal hit count.

    A mode with no events of that mode is left blank and is not passed to
    the scorer. The caller leaves those blanks out of the walk-forward mean.
    """
    events = summarize_events(table, index, alarms)
    rows = []
    for mode, selected, has_events in (
        ("combined", COMBINED, combined_events),
        ("anomalies", ANOMALIES_ONLY, anomaly_events),
    ):
        note = ""
        if not has_events:
            f05 = precision = recall = None
            note = "no_events"
        else:
            f05, precision, recall, note = _one_mode(table, index, alarms, selected, log_path)
        rows.append(
            ScoredRow(
                detector=detector,
                split=split,
                mode=mode,
                f05=f05,
                precision=precision,
                recall=recall,
                rare_hits=events["rare_nominal_with_alarm"],
                rare_total=events["rare_nominal_total"],
                anomalies=events["anomalies"],
                parameters=parameters,
                seed=seed,
                detail=(detail + " " + note).strip(),
                selected=0,
            )
        )
    return rows
