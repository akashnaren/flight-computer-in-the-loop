"""Causal detectors for Mission 1 lightweight channels.

Usage:
    python -m pipeline.stage2 --data-dir data

The command reuses the stage 1 cache, checks that Global STD5 combined
is still 0.25268680372486935, then fits IQR rules, a small TCN, and the
published Telemanom-ESA weights when they download without a login.
Quantiles, thresholds, seeds, and post-processing are chosen on the
validation tail only. Test labels are used after that choice.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval.contract import write_scores
from eval.official_esa import ESAScores
from eval.scoring import COMBINED, labels_for_scoring, prediction_frame, score_modes, summarize_events
from models.error_threshold import trailing_error_alarms
from models.forecaster import CausalForecaster, NormStats, absolute_errors, parameter_count, train_forecaster
from models.global_std import fit_means_stds, predict
from models.iqr import IQRSpec, alarms_from_quartiles, alarms_from_rolling, fences, fit_quartiles, mask_from_fences
from models.postprocess import apply_postprocess
from models.rolling import rolling_quartiles
from models.selection import Candidate, choose_candidate
from models.telemanom import WINDOW as TELEMANOM_WINDOW
from models.telemanom import keras_parameter_count
from pipeline.labels import count_categories
from pipeline.mission import MISSION1
from pipeline.reference_models import chronos_report
from pipeline.splits import validation_mask
from pipeline.telemanom_esa import (
    ARCHIVE_SHA256,
    H5_SHA256,
    LICENSE as TELEMANOM_LICENSE,
    RECONSTRUCTION_ROWS,
    SOURCE as TELEMANOM_SOURCE,
    TelemanomUnavailable,
    cached_errors,
    load_published,
)
from pipeline.stage1 import ensure_mission_dir, find_mission_dir, load_prepared
from pipeline.telecommands import telecommand_matrix


GATE_COMBINED = 0.25268680372486935
GLOBAL_ALPHAS = (1.5, 3.5, 6.0, 10.0, 15.0)
TRAILING_WINDOWS = (2880, 20160, 140000)
TRAILING_ALPHAS = (1.5, 3.0, 3.5, 6.0)
TRAILING_SCOPES = ("per_channel", "sum", "per_or_sum")
ERROR_WINDOWS = (2880, 20160, 140000)
ERROR_PAIRS = ((1.5, 1.5), (3.0, 3.0), (3.0, 4.0), (3.5, 3.5))
ERROR_QUANTILES = (0.99, 0.995, 0.999)
POST_KS = (1, 3, 5)
POST_EXTENDS = (0, 2, 10)
TC_HOLDS = (0, 1, 5, 20)
SEEDS = (0, 1, 2)
TCN_WINDOW = 64
TCN_HIDDEN = 16
TCN_KERNEL = 5
TCN_DILATIONS = (1, 2, 4)
TCN_BATCH = 512
TCN_EPOCHS = 3
TCN_PATIENCE = 2
TCN_LR = 1e-3
SELECTION_VERSION = 1

RESULT_HEADER = (
    "detector,split,mode,f05,precision,recall,rare_hits,rare_total,anomalies,"
    "parameters,seed,detail,selected"
)


@dataclass
class FrozenError:
    kind: str
    quantile: float | None
    thresholds: list[float] | None
    window: int | None
    alpha: float | None
    beta: float | None
    post_k: int
    post_extend: int
    val_f05: float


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


class SplitScorer:
    """ESAScores on one split. Affiliation prints go to a log file."""

    def __init__(self, labels: pd.DataFrame, index: pd.DatetimeIndex, channels: list[str], log_path: Path) -> None:
        self.index = index
        self.channels = channels
        self.table = labels_for_scoring(labels, index, channels)
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def combined(self, alarms: np.ndarray) -> tuple[float, str]:
        if len(self.table) == 0:
            return 0.0, "no_events_inside_split"
        predictions = prediction_frame(self.index, alarms)
        metric = ESAScores(betas=0.5, select_labels=COMBINED)
        with self.log_path.open("a") as handle, contextlib.redirect_stdout(handle):
            try:
                scored = metric.score(self.table.drop(columns=["Channel"]), predictions)
            except ValueError as exc:
                if "zero-size array" not in str(exc):
                    raise
                return 0.0, "no_predicted_events"
        return float(scored["EW_F_0.50"]), ""

    def full(self, alarms: np.ndarray):
        note = ""
        modes = {}
        with self.log_path.open("a") as handle, contextlib.redirect_stdout(handle):
            try:
                modes = score_modes(self.table, self.index, alarms)
            except ValueError as exc:
                if "zero-size array" not in str(exc):
                    raise
                note = "no_predicted_events"
        events = summarize_events(self.table, self.index, alarms)
        packed = []
        for mode in ("combined", "anomalies"):
            if note:
                packed.append((mode, 0.0, None, None, note))
                continue
            scored = modes[mode]
            packed.append(
                (
                    mode,
                    float(scored["EW_F_0.50"]),
                    float(scored["EW_precision"]),
                    float(scored["EW_recall"]),
                    "",
                )
            )
        return packed, events


def _spec_label(spec: IQRSpec) -> str:
    column = "" if spec.column is None else f":{spec.column}"
    window = "global" if spec.window is None else str(spec.window)
    return (
        f"{spec.scope}{column} a={spec.alpha} b={spec.beta} w={window} "
        f"k={spec.post_k} ext={spec.post_extend}"
    )


def _global_specs(n_channels: int) -> list[IQRSpec]:
    specs = []
    for alpha in GLOBAL_ALPHAS:
        for scope in ("per_channel", "sum", "per_or_sum"):
            specs.append(IQRSpec(scope=scope, alpha=alpha, beta=alpha))
        for column in range(n_channels):
            specs.append(IQRSpec(scope="column", alpha=alpha, beta=alpha, column=column))
            specs.append(IQRSpec(scope="column_or_sum", alpha=alpha, beta=alpha, column=column))
    return specs


def _best(scored: list[tuple[float, IQRSpec, str]]) -> tuple[float, IQRSpec]:
    scored.sort(key=lambda item: (-item[0], _spec_label(item[1])))
    return scored[0][0], scored[0][1]


def predicted_runs(alarms: np.ndarray) -> int:
    """How many times the global alarm turns on. The scorer sees that series."""
    series = np.asarray(alarms).max(axis=1).astype(np.uint8)
    if series.size == 0:
        return 0
    starts = np.empty(series.size, dtype=bool)
    starts[0] = series[0] == 1
    if series.size > 1:
        starts[1:] = (series[1:] == 1) & (series[:-1] == 0)
    return int(starts.sum())


def search_score(scorer: SplitScorer, alarms: np.ndarray, run_limit: int = 8000) -> tuple[float, str]:
    """Score a validation candidate.

    A fence that chatters creates one predicted event per run. Affiliation
    inside unmodified ESAScores then becomes the slow part of the search.
    Configurations with more than ``run_limit`` runs are recorded as 0 and
    cannot win. The frozen winner is still scored with ESAScores, with no
    run limit, on the test set.
    """
    runs = predicted_runs(alarms)
    if runs > run_limit:
        return 0.0, f"skipped_{runs}_runs"
    return scorer.combined(alarms)


def _search_post(raw: np.ndarray, score_fn) -> tuple[int, int, float]:
    best_f05 = -1.0
    best_k = 1
    best_steps = 0
    for k in POST_KS:
        for steps in POST_EXTENDS:
            f05, note = score_fn(apply_postprocess(raw, k, steps))
            print(f"post k={k} ext={steps} val_f05={f05:.6g} {note}", flush=True)
            if f05 > best_f05:
                best_f05 = f05
                best_k = k
                best_steps = steps
    return best_k, best_steps, best_f05


def _suppress(alarms: np.ndarray, indicator: np.ndarray, hold: int) -> np.ndarray:
    """Zero alarms on a sample that has a command in the past ``hold`` steps or now."""
    indicator = np.asarray(indicator, dtype=bool)
    active = indicator.copy()
    for lag in range(1, hold + 1):
        active[lag:] = np.logical_or(active[lag:], indicator[:-lag])
    cleaned = np.array(alarms, copy=True)
    cleaned[active] = 0
    return cleaned


def _require_suffix(mask: np.ndarray) -> None:
    index = np.flatnonzero(mask)
    if len(index) == 0 or not np.all(mask[index[0] :]):
        raise ValueError("validation mask is empty or not a contiguous suffix")


def _history_segment(values: np.ndarray, val_mask: np.ndarray, window: int) -> tuple[np.ndarray, int]:
    first = int(np.flatnonzero(val_mask)[0])
    start = max(0, first - (window - 1))
    return values[start:], first - start


def _trailing_slice(values: np.ndarray, spec: IQRSpec, prefix: int) -> np.ndarray:
    return alarms_from_rolling(values, spec)[prefix:]


def _rows(detector, split, packed, parameters, seed, detail) -> list[ScoredRow]:
    mode_rows, events = packed
    rows = []
    for mode, f05, precision, recall, note in mode_rows:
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


def _mean_spread(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1:
        return float(array[0]), 0.0
    return float(array.mean()), float(array.std(ddof=1))


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _indicator(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(len(values), dtype=bool)
    return np.any(values != 0, axis=1)


def search_iqr(train: dict, val_mask: np.ndarray, scorer: SplitScorer, tc_train: np.ndarray | None, grid_path: Path):
    values = train["values"]
    labels = train["labels"]
    fit_mask = ~val_mask
    fitted = fit_quartiles(values, labels, fit_mask)
    val_values = values[val_mask]
    grid = ["family,spec,val_f05,note"]
    scored = []
    for spec in _global_specs(values.shape[1]):
        f05, note = search_score(scorer, alarms_from_quartiles(val_values, fitted, spec))
        grid.append(f"global_iqr,{_spec_label(spec)},{_num(f05)},{note}")
        scored.append((f05, spec, note))
        print(f"global {_spec_label(spec)} val_f05={f05:.6g} {note}", flush=True)
    _raw_f05, global_spec = _best(scored)
    raw = alarms_from_quartiles(val_values, fitted, replace(global_spec, post_k=1, post_extend=0))
    k, steps, global_val = _search_post(raw, lambda alarms: search_score(scorer, alarms))
    global_spec = replace(global_spec, post_k=k, post_extend=steps)
    grid.append(f"global_iqr_post,{_spec_label(global_spec)},{_num(global_val)},")
    print(f"global winner {_spec_label(global_spec)} {global_val:.6g}", flush=True)

    scored = []
    for window in TRAILING_WINDOWS:
        segment, prefix = _history_segment(values, val_mask, window)
        per_q1, per_q3 = rolling_quartiles(segment, window)
        sum_q1, sum_q3 = rolling_quartiles(segment.sum(axis=1), window)
        for alpha in TRAILING_ALPHAS:
            for scope in TRAILING_SCOPES:
                spec = IQRSpec(scope=scope, alpha=alpha, beta=alpha, window=window)
                alarms = mask_from_fences(segment, per_q1, per_q3, sum_q1, sum_q3, spec)[prefix:]
                f05, note = search_score(scorer, alarms)
                grid.append(f"trailing_iqr,{_spec_label(spec)},{_num(f05)},{note}")
                scored.append((f05, spec, note))
                print(f"trailing {_spec_label(spec)} val_f05={f05:.6g} {note}", flush=True)
    _raw_f05, trailing_spec = _best(scored)
    segment, prefix = _history_segment(values, val_mask, int(trailing_spec.window))
    raw = alarms_from_rolling(segment, replace(trailing_spec, post_k=1, post_extend=0))[prefix:]
    k, steps, trailing_val = _search_post(raw, lambda alarms: search_score(scorer, alarms))
    trailing_spec = replace(trailing_spec, post_k=k, post_extend=steps)
    grid.append(f"trailing_iqr_post,{_spec_label(trailing_spec)},{_num(trailing_val)},")
    print(f"trailing winner {_spec_label(trailing_spec)} {trailing_val:.6g}", flush=True)

    if global_val >= trailing_val:
        family = "global_iqr"
        base = alarms_from_quartiles(val_values, fitted, global_spec)
        base_val = global_val
    else:
        family = "trailing_iqr"
        segment, prefix = _history_segment(values, val_mask, int(trailing_spec.window))
        base = alarms_from_rolling(segment, trailing_spec)[prefix:]
        base_val = trailing_val
    hold = 0
    hold_val = base_val
    if tc_train is not None and tc_train.shape[1] > 0:
        indicator = _indicator(tc_train)[val_mask]
        for candidate_hold in TC_HOLDS:
            alarms = _suppress(base, indicator, candidate_hold)
            f05, note = search_score(scorer, alarms)
            grid.append(f"suppress_{family},hold={candidate_hold},{_num(f05)},{note}")
            print(f"suppress {family} hold={candidate_hold} val_f05={f05:.6g} {note}", flush=True)
            if f05 > hold_val or (f05 == hold_val and candidate_hold < hold):
                hold_val = f05
                hold = candidate_hold
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    grid_path.write_text("\n".join(grid) + "\n")
    return global_spec, global_val, trailing_spec, trailing_val, family, hold, hold_val


def _grid_line(path: Path, family: str, spec: str, f05: float, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("family,spec,val_f05,note\n")
    with path.open("a") as handle:
        handle.write(f"{family},{spec},{_num(f05)},{note}\n")


def search_error_threshold(
    errors,
    valid,
    scored_from: int,
    nominal_scored: np.ndarray,
    score_fn,
    grid_path: Path,
    family: str,
) -> FrozenError:
    scored_errors = errors[scored_from:]
    scored_valid = valid[scored_from:]
    fit = nominal_scored & scored_valid
    if not np.any(fit):
        raise ValueError("no nominal validation errors to fit a threshold")
    best: tuple[float, FrozenError] | None = None

    def consider(f05: float, choice: FrozenError) -> None:
        nonlocal best
        if best is None or f05 > best[0]:
            best = (f05, choice)

    for quantile in ERROR_QUANTILES:
        thresholds = np.quantile(scored_errors[fit], quantile, axis=0)
        raw = ((scored_errors > thresholds) & scored_valid[:, None]).astype(np.uint8)
        f05, note = score_fn(raw)
        print(f"error static q={quantile} val_f05={f05:.6g} {note}", flush=True)
        _grid_line(grid_path, family, f"static q={quantile}", f05, note)
        consider(f05, FrozenError("static", quantile, thresholds.tolist(), None, None, None, 1, 0, f05))
    for window in ERROR_WINDOWS:
        start = max(0, scored_from - window)
        window_errors = errors[start:]
        offset = scored_from - start
        q1, q3 = rolling_quartiles(window_errors, window)
        for alpha, beta in ERROR_PAIRS:
            lower, upper = fences(q1, q3, alpha, beta)
            raw = ((window_errors < lower) | (window_errors > upper)).astype(np.uint8)[offset:]
            raw = (raw & scored_valid[:, None]).astype(np.uint8)
            f05, note = score_fn(raw)
            print(f"error trailing w={window} a={alpha} b={beta} val_f05={f05:.6g} {note}", flush=True)
            _grid_line(grid_path, family, f"trailing w={window} a={alpha} b={beta}", f05, note)
            consider(f05, FrozenError("trailing", None, None, window, alpha, beta, 1, 0, f05))
    if best is None:
        raise ValueError("error threshold search produced no candidate")
    choice = best[1]
    if choice.kind == "static":
        thresholds = np.asarray(choice.thresholds)
        raw = ((scored_errors > thresholds) & scored_valid[:, None]).astype(np.uint8)
    else:
        start = max(0, scored_from - int(choice.window))
        window_errors = errors[start:]
        offset = scored_from - start
        q1, q3 = rolling_quartiles(window_errors, int(choice.window))
        lower, upper = fences(q1, q3, float(choice.alpha), float(choice.beta))
        raw = ((window_errors < lower) | (window_errors > upper)).astype(np.uint8)[offset:]
        raw = (raw & scored_valid[:, None]).astype(np.uint8)
    k, steps, post_f05 = _search_post(raw, score_fn)
    _grid_line(grid_path, family, f"post k={k} ext={steps}", post_f05, "chosen")
    return replace(choice, post_k=k, post_extend=steps, val_f05=post_f05)


def apply_error_threshold(errors, valid, scored_from: int, choice: FrozenError) -> np.ndarray:
    scored_valid = valid[scored_from:]
    if choice.kind == "static":
        thresholds = np.asarray(choice.thresholds, dtype=np.float64)
        raw = ((errors[scored_from:] > thresholds) & scored_valid[:, None]).astype(np.uint8)
    elif choice.kind == "trailing":
        window = int(choice.window)
        start = max(0, scored_from - window)
        window_errors = errors[start:]
        offset = scored_from - start
        raw_full = trailing_error_alarms(
            window_errors,
            np.ones(len(window_errors), dtype=bool),
            window,
            float(choice.alpha),
            float(choice.beta),
        )
        raw = (raw_full[offset:] & scored_valid[:, None]).astype(np.uint8)
    else:
        raise ValueError(f"unknown error threshold {choice.kind!r}")
    return apply_postprocess(raw, choice.post_k, choice.post_extend)


def _load_or_train(path: Path, values, labels, fit_mask, val_mask, n_targets: int, seed: int):
    norm_path = path.with_suffix(".npz")
    if path.exists() and norm_path.exists():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = CausalForecaster(blob["n_in"], blob["n_out"], blob["hidden"], blob["kernel"], tuple(blob["dilations"]))
        model.load_state_dict(blob["state"])
        model.eval()
        with np.load(norm_path) as stored:
            norm = NormStats(mean=stored["mean"], std=stored["std"])
        print(f"loaded {path}", flush=True)
        return model, norm
    model, norm, history = train_forecaster(
        values,
        labels,
        fit_mask,
        val_mask,
        n_targets=n_targets,
        seed=seed,
        window=TCN_WINDOW,
        hidden=TCN_HIDDEN,
        kernel=TCN_KERNEL,
        dilations=TCN_DILATIONS,
        batch_size=TCN_BATCH,
        max_epochs=TCN_EPOCHS,
        patience=TCN_PATIENCE,
        lr=TCN_LR,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": model.state_dict(),
            "n_in": model.n_in,
            "n_out": model.n_out,
            "hidden": TCN_HIDDEN,
            "kernel": TCN_KERNEL,
            "dilations": TCN_DILATIONS,
        },
        path,
    )
    np.savez(
        norm_path,
        mean=norm.mean,
        std=norm.std,
        epochs=np.array([history.epochs]),
        val_mse=np.array([history.best_val_mse]),
    )
    print(
        f"trained {path.name} epochs {history.epochs} val_mse {history.best_val_mse:.6g} "
        f"params {parameter_count(model)}",
        flush=True,
    )
    return model, norm


def _load_telecommands(mission_dir: Path, train_index, test_index, derived: Path):
    path = derived / "mission1_tc_priority3_v1.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as blob:
            names = [str(name) for name in blob["names"].tolist()]
            loaded = {"names": names, "train": blob["train"], "test": blob["test"]}
        print(f"loaded telecommands {path} columns {len(names)}", flush=True)
        return loaded
    matrix = telecommand_matrix(mission_dir, MISSION1, {"train": train_index, "test": test_index})
    np.savez(
        path,
        names=np.array(matrix["names"]),
        train=matrix["values"]["train"],
        test=matrix["values"]["test"],
    )
    nonzero = float(np.mean(matrix["values"]["train"] != 0)) if matrix["values"]["train"].size else 0.0
    print(
        f"telecommands {len(matrix['names'])} missing {matrix['missing']} "
        f"train nonzero fraction {nonzero:.6g}",
        flush=True,
    )
    return {"names": matrix["names"], "train": matrix["values"]["train"], "test": matrix["values"]["test"]}


def _forecast_alarms(model, norm, values: np.ndarray, origin: int, choice: FrozenError) -> np.ndarray:
    history = max(ERROR_WINDOWS)
    start = max(0, origin - history - TCN_WINDOW)
    segment = values[start:]
    scored_from = origin - start
    errors, valid = absolute_errors(model, segment, norm, TCN_WINDOW)
    return apply_error_threshold(errors, valid, scored_from, choice)


def _choice_detail(choice: FrozenError) -> str:
    return (
        f"{choice.kind} q={choice.quantile} w={choice.window} a={choice.alpha} b={choice.beta} "
        f"k={choice.post_k} ext={choice.post_extend}"
    )


def _add_telemanom(
    add_detector,
    derived: Path,
    train: dict,
    test: dict,
    val_mask: np.ndarray,
    val_scorer: SplitScorer,
    grid_path: Path,
    use_cache: bool,
) -> str:
    """Score published weights with a validation-chosen causal threshold.

    Returns an empty string when the detector was added, or the reason it
    was not run. The shipped reconstruction is a different series and is
    not passed to the scorer.
    """
    archive = derived / "telemanom_esa_channels41_46.tar.gz"
    directory = derived / "telemanom_esa"
    try:
        model, means, stds, digest = load_published(archive, directory)
    except TelemanomUnavailable as exc:
        print(f"telemanom not run: {exc}", flush=True)
        return str(exc)
    if digest != ARCHIVE_SHA256:
        return f"archive sha256 {digest} did not match the recorded hash"
    parameters = keras_parameter_count(model)
    history = max(ERROR_WINDOWS)
    val_origin = int(np.flatnonzero(val_mask)[0])
    choice_path = derived / "stage2" / f"telemanom_esa_v{SELECTION_VERSION}.threshold.json"
    val_errors, val_valid, val_from = cached_errors(
        derived / "telemanom_esa_val_errors_v1.npz",
        model,
        means,
        stds,
        train["values"],
        val_origin,
        history,
    )
    if use_cache and choice_path.exists():
        choice = FrozenError(**json.loads(choice_path.read_text()))
        print(f"loaded telemanom threshold {choice_path} val_f05 {choice.val_f05}", flush=True)
    else:
        choice = search_error_threshold(
            val_errors,
            val_valid,
            val_from,
            np.all(train["labels"][val_mask] == 0, axis=1),
            lambda alarms: search_score(val_scorer, alarms),
            grid_path,
            "telemanom_esa",
        )
        _save_json(choice_path, asdict(choice))
    val_alarms = apply_error_threshold(val_errors, val_valid, val_from, choice)
    joined = np.vstack([train["values"], test["values"]])
    test_errors, test_valid, test_from = cached_errors(
        derived / "telemanom_esa_test_errors_v1.npz",
        model,
        means,
        stds,
        joined,
        len(train["values"]),
        history,
    )
    test_alarms = apply_error_threshold(test_errors, test_valid, test_from, choice)
    detail = (
        f"{TELEMANOM_SOURCE} license {TELEMANOM_LICENSE} "
        f"archive sha256 {ARCHIVE_SHA256} model.h5 sha256 {H5_SHA256} "
        f"window {TELEMANOM_WINDOW} {_choice_detail(choice)} "
        f"shipped reconstruction has {RECONSTRUCTION_ROWS} rows and was not aligned to this test set"
    )
    add_detector("Telemanom-ESA", float(choice.val_f05), parameters, "", detail, val_alarms, test_alarms)
    return ""


def ensure_extracted(data_dir: Path, download: bool) -> Path:
    """Open the mission tree, including a Deflate64 member.

    ``ensure_mission_dir`` unzips with the standard library. CPython 3.12
    rejects compression method 9, which ``channels.csv`` uses in the v2
    archive. The system ``unzip`` extracts that member. Stage 1's function
    is unchanged and is used once the tree is already on disk.
    """
    try:
        return ensure_mission_dir(data_dir, download=download)
    except NotImplementedError:
        print("standard-library unzip does not support a Deflate64 member; using unzip", flush=True)
        archive = data_dir / "ESA-Mission1.zip"
        subprocess.run(["unzip", "-o", str(archive), "-d", str(data_dir)], check=True)
        mission = find_mission_dir(data_dir)
        if mission is None:
            raise FileNotFoundError(f"unzipped {archive} but found no labels.csv")
        return mission


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score causal stage 2 detectors on Mission 1 lightweight.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-grid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    torch.set_num_threads(4)
    mission_dir = ensure_extracted(args.data_dir, download=args.download)
    cache_path = args.data_dir / "derived" / "mission1_lightweight_v1.npz"
    prepared, labels = load_prepared(mission_dir, cache_path, args.use_cache, args.full_grid)
    train = prepared["train"]
    test = prepared["test"]
    channels = list(train["channels"])
    if channels != list(MISSION1.lightweight_channels):
        raise ValueError(f"channels are {channels}, expected the lightweight subset")

    derived = args.data_dir / "derived"
    log_path = derived / "stage2_affiliation.log"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_mask = validation_mask(train["index"], MISSION1.validation_start, MISSION1.test_split)
    _require_suffix(val_mask)
    fit_mask = ~val_mask
    val_index = train["index"][val_mask]
    val_scorer = SplitScorer(labels, val_index, channels, log_path)
    test_scorer = SplitScorer(labels, test["index"], channels, log_path)
    print(
        f"fit rows {int(fit_mask.sum())} validation rows {int(val_mask.sum())} "
        f"validation events {count_categories(val_scorer.table)} "
        f"test events {count_categories(test_scorer.table)}",
        flush=True,
    )

    print("scoring Global STD5 gate", flush=True)
    means, stds = fit_means_stds(train["values"], train["labels"])
    std_alarms = predict(test["values"], means, stds, tol=5.0)
    rows = _rows("Global STD5", "test", test_scorer.full(std_alarms), 0, "", "stage 1 gate, tol=5")
    gate_combined = next(row.f05 for row in rows if row.mode == "combined")
    gate_ok = float(gate_combined) == GATE_COMBINED
    print(f"GATE Global STD5 combined {gate_combined!r} expected {GATE_COMBINED!r} ok {gate_ok}", flush=True)

    tc = _load_telecommands(mission_dir, train["index"], test["index"], derived)
    selection_path = derived / f"stage2_iqr_v{SELECTION_VERSION}.json"
    grid_path = args.output_dir / "stage2_validation_grid.csv"
    if args.use_cache and selection_path.exists():
        saved = json.loads(selection_path.read_text())
        global_spec = IQRSpec(**saved["global_spec"])
        trailing_spec = IQRSpec(**saved["trailing_spec"])
        global_val = float(saved["global_val"])
        trailing_val = float(saved["trailing_val"])
        suppress_family = saved["suppress_family"]
        suppress_hold = int(saved["suppress_hold"])
        suppress_val = float(saved["suppress_val"])
        print(f"loaded IQR selection {selection_path}", flush=True)
    else:
        global_spec, global_val, trailing_spec, trailing_val, suppress_family, suppress_hold, suppress_val = search_iqr(
            train, val_mask, val_scorer, tc["train"], grid_path
        )
        _save_json(
            selection_path,
            {
                "global_spec": asdict(global_spec),
                "trailing_spec": asdict(trailing_spec),
                "global_val": global_val,
                "trailing_val": trailing_val,
                "suppress_family": suppress_family,
                "suppress_hold": suppress_hold,
                "suppress_val": suppress_val,
            },
        )

    fitted = fit_quartiles(train["values"], train["labels"], fit_mask)
    candidates: list[Candidate] = []
    alarm_bank: dict[str, np.ndarray] = {}

    def add_detector(detector: str, val_f05: float, parameters: int, seed: str, detail: str, val_alarms, test_alarms) -> None:
        if len(val_alarms) != len(val_scorer.index) or len(test_alarms) != len(test_scorer.index):
            raise ValueError(
                f"{detector} alarm lengths val {len(val_alarms)} test {len(test_alarms)} "
                f"do not match the split lengths {len(val_scorer.index)} and {len(test_scorer.index)}"
            )
        rows.extend(_rows(detector, "validation", val_scorer.full(val_alarms), parameters, seed, detail))
        rows.extend(_rows(detector, "test", test_scorer.full(test_alarms), parameters, seed, detail))
        candidates.append(Candidate(detector, val_f05, parameters, True))
        alarm_bank[detector] = test_alarms
        test_f05 = rows[-2].f05 if rows[-1].mode == "anomalies" else rows[-1].f05
        print(f"{detector} val {val_f05:.6g} test combined {test_f05}", flush=True)

    global_val_alarms = alarms_from_quartiles(train["values"][val_mask], fitted, global_spec)
    global_test_alarms = alarms_from_quartiles(test["values"], fitted, global_spec)
    add_detector("global_iqr", global_val, 0, "", _spec_label(global_spec), global_val_alarms, global_test_alarms)

    trail_segment, trail_prefix = _history_segment(train["values"], val_mask, int(trailing_spec.window))
    trail_val = _trailing_slice(trail_segment, trailing_spec, trail_prefix)
    prefix = min(int(trailing_spec.window) - 1, len(train["values"]))
    trail_input = np.vstack([train["values"][-prefix:], test["values"]])
    trail_test = _trailing_slice(trail_input, trailing_spec, prefix)
    add_detector("trailing_iqr", trailing_val, 0, "", _spec_label(trailing_spec), trail_val, trail_test)

    if suppress_hold > 0:
        parent_val = global_val_alarms if suppress_family == "global_iqr" else trail_val
        parent_test = global_test_alarms if suppress_family == "global_iqr" else trail_test
        detail = f"suppress {suppress_family} hold={suppress_hold}"
        add_detector(
            "iqr_tc_suppress",
            suppress_val,
            0,
            "",
            detail,
            _suppress(parent_val, _indicator(tc["train"])[val_mask], suppress_hold),
            _suppress(parent_test, _indicator(tc["test"]), suppress_hold),
        )
    else:
        print(f"telecommand suppression kept hold 0 on {suppress_family}", flush=True)

    n_targets = len(channels)
    forecasters = []
    for name, with_tc in (("tcn", False), ("tcn_tc", True)):
        if with_tc and tc["train"].shape[1] == 0:
            print("no priority>=3 telecommand columns, tcn_tc not trained", flush=True)
            continue
        for seed in SEEDS:
            train_values = train["values"] if not with_tc else np.hstack([train["values"], tc["train"]])
            weight_path = derived / "stage2" / f"{name}_v{SELECTION_VERSION}_seed{seed}.pt"
            model, norm = _load_or_train(weight_path, train_values, train["labels"], fit_mask, val_mask, n_targets, seed)
            choice_path = weight_path.with_suffix(".threshold.json")
            if args.use_cache and choice_path.exists():
                choice = FrozenError(**json.loads(choice_path.read_text()))
                print(f"loaded threshold {choice_path} val_f05 {choice.val_f05}", flush=True)
            else:
                origin = int(np.flatnonzero(val_mask)[0])
                # Errors on the training array, scored from the validation origin.
                start = max(0, origin - max(ERROR_WINDOWS) - TCN_WINDOW)
                errors, valid = absolute_errors(model, train_values[start:], norm, TCN_WINDOW)
                choice = search_error_threshold(
                    errors,
                    valid,
                    origin - start,
                    np.all(train["labels"][val_mask] == 0, axis=1),
                    lambda alarms: search_score(val_scorer, alarms),
                    grid_path,
                    f"{name}_seed{seed}",
                )
                _save_json(choice_path, asdict(choice))
                del errors
            forecasters.append(
                {
                    "name": name,
                    "seed": seed,
                    "model": model,
                    "norm": norm,
                    "choice": choice,
                    "parameters": parameter_count(model),
                    "with_tc": with_tc,
                    "train_values": train_values,
                }
            )

    for item in forecasters:
        test_values = test["values"] if not item["with_tc"] else np.hstack([test["values"], tc["test"]])
        train_values = item["train_values"]
        detector = f"{item['name']}_seed{item['seed']}"
        val_origin = int(np.flatnonzero(val_mask)[0])
        val_alarms = _forecast_alarms(item["model"], item["norm"], train_values, val_origin, item["choice"])
        joined = np.vstack([train_values, test_values])
        test_alarms = _forecast_alarms(item["model"], item["norm"], joined, len(train_values), item["choice"])
        add_detector(
            detector,
            float(item["choice"].val_f05),
            item["parameters"],
            str(item["seed"]),
            _choice_detail(item["choice"]),
            val_alarms,
            test_alarms,
        )
        del item["train_values"]

    for family in ("tcn", "tcn_tc"):
        family_rows = [row for row in rows if row.detector.startswith(family + "_seed") and row.split == "test"]
        if not family_rows:
            continue
        for mode in ("combined", "anomalies"):
            scores = [float(row.f05) for row in family_rows if row.mode == mode and row.f05 is not None]
            if not scores:
                continue
            mean, spread = _mean_spread(scores)
            hits = [row.rare_hits for row in family_rows if row.mode == mode]
            rows.append(
                ScoredRow(
                    detector=f"{family}_mean",
                    split="test",
                    mode=mode,
                    f05=mean,
                    precision=None,
                    recall=None,
                    rare_hits=None,
                    rare_total=family_rows[0].rare_total,
                    anomalies=family_rows[0].anomalies,
                    parameters=family_rows[0].parameters,
                    seed="0,1,2",
                    detail=f"mean of seeds; sample std {spread!r}; rare hits per seed {hits}",
                    selected=0,
                )
            )

    telemanom_note = _add_telemanom(
        add_detector,
        derived,
        train,
        test,
        val_mask,
        val_scorer,
        grid_path,
        args.use_cache,
    )

    chosen = choose_candidate(candidates)
    for row in rows:
        if row.detector == chosen.name:
            row.selected = 1
    score_path = derived / "mission1_lightweight_stage2_scores.csv"
    write_scores(score_path, alarm_bank[chosen.name])
    print(
        f"selected {chosen.name} validation combined {chosen.val_f05!r} parameters {chosen.parameters}",
        flush=True,
    )
    print(f"wrote {score_path}", flush=True)

    table_path = args.output_dir / "stage2_results.csv"
    table_path.write_text(render_table(rows) + "\n")
    print(f"wrote {table_path} before reference probes", flush=True)

    if telemanom_note:
        rows.append(
            ScoredRow(
                "Telemanom-ESA", "test", "combined", None, None, None, None, None, None, None, "",
                "not_run " + telemanom_note, 0,
            )
        )
    chronos = chronos_report(len(test["index"]))
    rows.append(
        ScoredRow(
            "Chronos-2", "test", "combined", None, None, None, None, None, None, None, "",
            "not_run " + chronos["reason"], 0,
        )
    )
    table = render_table(rows)
    print(table, flush=True)
    table_path.write_text(table + "\n")
    print(f"wrote {table_path}", flush=True)
    print(f"GATE_OK {gate_ok}", flush=True)
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
