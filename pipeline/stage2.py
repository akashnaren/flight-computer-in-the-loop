"""Causal detectors for Mission 1 lightweight channels.

Usage:
    python -m pipeline.stage2 --data-dir data

The command reuses the stage 1 cache and checks that Global STD5 combined
is still 0.25268680372486935. Fences, thresholds, and TCN weights are
chosen by walk-forward blocks inside the training period. Each frozen
candidate is then scored once on the official test split.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval.contract import write_scores
from models.forecaster import parameter_count
from models.global_std import fit_means_stds, predict
from models.iqr import IQRSpec
from models.selection import Candidate, choose_candidate, choose_neural
from models.telemanom import WINDOW as TELEMANOM_WINDOW
from models.telemanom import keras_parameter_count
from pipeline.chronos_ref import CHRONOS_CONTEXT, run_chronos
from pipeline.mission import MISSION1
from pipeline.stage1 import ensure_mission_dir, find_mission_dir, load_prepared
from pipeline.stage2_score import BlockView, build_blocks, rows_for_alarms
from pipeline.stage2_search import (
    ERROR_WINDOWS,
    FrozenError,
    apply_error_choice,
    block_iqr_alarms,
    choice_detail,
    search_error_thresholds,
    search_iqr,
    search_suppression,
    spec_label,
    suppress,
    test_iqr_alarms,
)
from pipeline.stage2_table import ScoredRow, render_table
from pipeline.stage2_tcn import (
    CONFIGS,
    SEEDS,
    block_errors,
    cached_series_errors,
    load_choice,
    load_or_train,
    save_choice,
)
from pipeline.telecommands import telecommand_matrix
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
from pipeline.walkforward import BLOCK_COUNT, block_length, mean_defined, walk_forward_blocks


GATE_COMBINED = 0.25268680372486935
SELECTION_VERSION = 2
PRUNED_REASON = (
    "not_run. Pruned Telemanom-ESA is the same LSTM with min_error_value 0.007 and the "
    "Hundman dynamic threshold: smoothed error, an epsilon search over z in 2.5..12 inside "
    "a window that includes the samples being scored, and sequence pruning with p=0.13. "
    "That window looks ahead and uses other sequences in the window, so it is not causal. "
    "The published anomaly_scores_Pruned.ts has 521280 rows, not this 7364161-row test. "
    "The shipped hyper_params.json has min_error_value 0, epochs 1000 and patience 300, "
    "not the paper's lightweight schedule of 35 epochs, patience 10 and min_error 0.007. "
    "Retraining that schedule was 0.5906 s/step, 35000 steps, about 5.74 hours, above the "
    "2 hour cutoff. The published combined 0.786 was not reproduced."
)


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


def _load_telecommands(mission_dir: Path, train_index, test_index, derived: Path) -> dict:
    path = derived / "mission1_tc_priority3_v1.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as blob:
            names = [str(name) for name in blob["names"].tolist()]
            loaded = {"names": names, "train": blob["train"], "test": blob["test"]}
        print(f"loaded telecommands {path} columns {len(names)}", flush=True)
        return loaded
    matrix = telecommand_matrix(mission_dir, MISSION1, {"train": train_index, "test": test_index})
    np.savez(path, names=np.array(matrix["names"]), train=matrix["values"]["train"], test=matrix["values"]["test"])
    print(f"telecommands {len(matrix['names'])} missing {matrix['missing']}", flush=True)
    return {"names": matrix["names"], "train": matrix["values"]["train"], "test": matrix["values"]["test"]}


def _indicator(values: np.ndarray) -> np.ndarray:
    if values.size == 0 or values.shape[1] == 0:
        return np.zeros(len(values), dtype=bool)
    return np.any(values != 0, axis=1)


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _mean_spread(scores: list[float]) -> tuple[float, float]:
    array = np.asarray(scores, dtype=np.float64)
    if len(array) == 0:
        return 0.0, 0.0
    if len(array) == 1:
        return float(array[0]), 0.0
    return float(array.mean()), float(array.std(ddof=1))


def _extend(rows: list[ScoredRow], produced: list[ScoredRow]) -> list[ScoredRow]:
    rows.extend(produced)
    return produced


def _score_split(
    rows: list[ScoredRow],
    detector: str,
    split: str,
    table: pd.DataFrame,
    index: pd.DatetimeIndex,
    alarms: np.ndarray,
    parameters: int,
    seed: str,
    detail: str,
    log_path: Path,
    combined_events: bool,
    anomaly_events: bool,
) -> list[ScoredRow]:
    return _extend(
        rows,
        rows_for_alarms(
            detector, split, table, index, alarms, parameters, seed, detail, log_path,
            combined_events=combined_events, anomaly_events=anomaly_events,
        ),
    )


def _record_blocks(
    rows: list[ScoredRow],
    detector: str,
    views: list[BlockView],
    alarms: list[np.ndarray],
    parameters: int,
    seed: str,
    detail: str,
    log_path: Path,
) -> float:
    combined: list[float | None] = []
    anomalies: list[float | None] = []
    rare_hits = 0
    rare_total = 0
    anomaly_ids = 0
    for view, block_alarms in zip(views, alarms):
        produced = _score_split(
            rows, detector, view.label, view.table, view.index, block_alarms, parameters, seed, detail, log_path,
            view.has_combined(), view.has_anomalies(),
        )
        combined.append(produced[0].f05)
        anomalies.append(produced[1].f05)
        rare_hits += produced[0].rare_hits or 0
        rare_total += produced[0].rare_total or 0
        anomaly_ids += produced[0].anomalies or 0
    combined_mean = mean_defined(combined)
    rows.append(
        ScoredRow(
            detector, "walkforward", "combined", combined_mean, None, None, rare_hits, rare_total, anomaly_ids,
            parameters, seed,
            detail + f" mean of blocks with events; per block {combined}",
            0,
        )
    )
    rows.append(
        ScoredRow(
            detector, "walkforward", "anomalies", mean_defined(anomalies), None, None, rare_hits, rare_total,
            anomaly_ids, parameters, seed,
            detail + f" mean of blocks with anomalies; per block {anomalies}",
            0,
        )
    )
    print(f"{detector} walk-forward combined {combined_mean:.6g} anomalies {mean_defined(anomalies):.6g}", flush=True)
    return combined_mean


def _bundle(errors: np.ndarray, valid: np.ndarray, origin: int, view: BlockView, labels: np.ndarray):
    local_end = view.end - origin
    nominal = np.zeros(local_end, dtype=bool)
    nominal[: view.start - origin] = np.all(labels[origin:view.start] == 0, axis=1)
    nominal &= valid[:local_end]
    return errors[:local_end], valid[:local_end], nominal


def _fit_iqr(train_values, train_labels, views, tc_train, derived: Path, log_path: Path, use_cache: bool):
    path = derived / f"stage2_iqr_v{SELECTION_VERSION}.json"
    if use_cache and path.exists():
        saved = json.loads(path.read_text())
        print(f"loaded IQR selection {path}", flush=True)
        return (
            IQRSpec(**saved["global_spec"]),
            IQRSpec(**saved["trailing_spec"]),
            saved["suppress_family"],
            int(saved["suppress_hold"]),
        )
    global_spec, global_mean, trailing_spec, trailing_mean = search_iqr(train_values, train_labels, views, log_path)
    family = "trailing_iqr" if trailing_mean > global_mean else "global_iqr"
    parent = trailing_spec if family == "trailing_iqr" else global_spec
    parent_mean = trailing_mean if family == "trailing_iqr" else global_mean
    block_alarms = [block_iqr_alarms(train_values, train_labels, view, parent) for view in views]
    indicators = [_indicator(tc_train[view.start:view.end]) for view in views]
    hold, _score = search_suppression(block_alarms, indicators, views, parent_mean, log_path)
    _save_json(
        path,
        {
            "global_spec": asdict(global_spec),
            "trailing_spec": asdict(trailing_spec),
            "global_mean": global_mean,
            "trailing_mean": trailing_mean,
            "suppress_family": family,
            "suppress_hold": hold,
        },
    )
    return global_spec, trailing_spec, family, hold


def _tcn_choice(blocks, views, use_cache: bool, choice_path: Path, log_path: Path) -> FrozenError:
    if use_cache and choice_path.exists():
        choice = load_choice(choice_path)
        print(f"loaded threshold {choice_path} search_f05 {choice.val_f05}", flush=True)
        return choice
    choice = search_error_thresholds(blocks, views, log_path)
    save_choice(choice_path, choice)
    return choice


def _train_blocks(derived, values, labels, views, block_rows, n_targets, seed, config, use_cache, log_path):
    name = config["name"]
    window = config["window"]
    dilations = config["dilations"]
    packed = []
    epochs = []
    mses = []
    for view in views:
        path = derived / "stage2" / f"{name}_v{SELECTION_VERSION}_block{view.start}_seed{seed}.pt"
        model, norm, epoch, mse = load_or_train(
            path, values, labels, view.start, block_rows, n_targets, seed, window, dilations
        )
        packed.append(block_errors(model, norm, values, labels, view.start, view.end, window))
        epochs.append(epoch)
        mses.append(mse)
        del model
    choice_path = derived / "stage2" / f"{name}_v{SELECTION_VERSION}_seed{seed}.threshold.json"
    choice = _tcn_choice(packed, views, use_cache, choice_path, log_path)
    alarms = [
        apply_error_choice(errors, valid, len(errors) - (view.end - view.start), choice, nominal)
        for (errors, valid, nominal), view in zip(packed, views)
    ]
    return choice, alarms, epochs, mses


def _final_tcn_alarms(derived, config, seed, train_values, train_labels, test_values, block_rows, choice):
    n_targets = train_labels.shape[1]
    path = derived / "stage2" / f"{config['name']}_v{SELECTION_VERSION}_final_seed{seed}.pt"
    model, norm, epochs, mse = load_or_train(
        path, train_values, train_labels, len(train_values), block_rows, n_targets, seed,
        config["window"], config["dilations"],
    )
    joined = np.vstack([train_values, test_values])
    cache = path.with_suffix(".errors.npz")
    errors, valid = cached_series_errors(cache, model, norm, joined, config["window"])
    fit = np.zeros(len(joined), dtype=bool)
    fit[: len(train_values)] = np.all(train_labels == 0, axis=1)
    alarms = apply_error_choice(errors, valid, len(train_values), choice, fit)
    count = parameter_count(model)
    del model, errors
    return alarms, count, epochs, mse


def _telemanom_blocks(derived, train_values, train_labels, views, use_cache, log_path):
    archive = derived / "telemanom_esa_channels41_46.tar.gz"
    try:
        model, means, stds, digest = load_published(archive, derived / "telemanom_esa")
    except TelemanomUnavailable as exc:
        print(f"telemanom not run: {exc}", flush=True)
        return None
    if digest != ARCHIVE_SHA256:
        print(f"telemanom archive hash {digest} did not match", flush=True)
        return None
    errors, valid, _scored_from = cached_errors(
        derived / "telemanom_esa_walk_v2.npz", model, means, stds, train_values, views[0].start, max(ERROR_WINDOWS)
    )
    # cached_errors aligns errors[0] with origin = view.start - history - window.
    series_origin = max(0, views[0].start - max(ERROR_WINDOWS) - TELEMANOM_WINDOW)
    bundles = [_bundle(errors, valid, series_origin, view, train_labels) for view in views]
    choice_path = derived / "stage2" / f"telemanom_esa_v{SELECTION_VERSION}.threshold.json"
    choice = load_choice(choice_path) if use_cache and choice_path.exists() else search_error_thresholds(bundles, views, log_path)
    if not choice_path.exists():
        save_choice(choice_path, choice)
    alarms = [
        apply_error_choice(bundle[0], bundle[1], view.start - series_origin, choice, bundle[2])
        for bundle, view in zip(bundles, views)
    ]
    return {
        "model": model,
        "means": means,
        "stds": stds,
        "parameters": keras_parameter_count(model),
        "choice": choice,
        "alarms": alarms,
    }


def _mark(rows: list[ScoredRow], name: str, flag: int) -> None:
    for row in rows:
        if row.detector == name and row.selected == 0:
            row.selected = flag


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
    prepared, labels = load_prepared(
        mission_dir, args.data_dir / "derived" / "mission1_lightweight_v1.npz", args.use_cache, args.full_grid
    )
    train = prepared["train"]
    test = prepared["test"]
    channels = list(train["channels"])
    if channels != list(MISSION1.lightweight_channels):
        raise ValueError(f"channels are {channels}, expected the lightweight subset")
    derived = args.data_dir / "derived"
    log_path = derived / "stage2_affiliation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    block_rows = block_length(train["index"], MISSION1.validation_start, MISSION1.test_split)
    ranges = walk_forward_blocks(len(train["values"]), block_rows, BLOCK_COUNT)
    views = build_blocks(labels, train["index"], channels, ranges)
    print(
        f"walk-forward blocks {BLOCK_COUNT} of {block_rows} rows ending at the test split. "
        "Each fence, threshold, and weight is fit only on rows before its block. "
        "The score is the mean corrected event-wise F0.5 over blocks that contain an event of that mode. "
        "N and the block length were fixed from the training calendar before this revision's test scores.",
        flush=True,
    )
    for view in views:
        print(
            f"  {view.label} rows {view.end - view.start} anomalies {view.anomalies} rare {view.rare_nominal}",
            flush=True,
        )

    print("scoring Global STD5 gate", flush=True)
    means, stds = fit_means_stds(train["values"], train["labels"])
    std_alarms = predict(test["values"], means, stds, tol=5.0)
    test_table = build_blocks(labels, test["index"], channels, [(0, len(test["index"]))])[0]
    rows: list[ScoredRow] = []
    _score_split(
        rows, "Global STD5", "test", test_table.table, test["index"], std_alarms, 0, "",
        "stage 1 gate, tol=5", log_path, True, True,
    )
    gate_combined = next(row.f05 for row in rows if row.mode == "combined")
    gate_ok = float(gate_combined) == GATE_COMBINED
    print(f"GATE Global STD5 combined {gate_combined!r} expected {GATE_COMBINED!r} ok {gate_ok}", flush=True)

    tc = _load_telecommands(mission_dir, train["index"], test["index"], derived)
    global_spec, trailing_spec, suppress_family, suppress_hold = _fit_iqr(
        train["values"], train["labels"], views, tc["train"], derived, log_path, args.use_cache
    )
    candidates: list[Candidate] = []
    test_alarms: dict[str, np.ndarray] = {}
    frozen: list[dict] = []

    def add_iqr(name: str, spec: IQRSpec, extra: str = "") -> None:
        alarms = [block_iqr_alarms(train["values"], train["labels"], view, spec) for view in views]
        detail = (spec_label(spec) + " " + extra).strip()
        score = _record_blocks(rows, name, views, alarms, 0, "", detail, log_path)
        candidates.append(Candidate(name, score, 0, True, False))
        frozen.append({"name": name, "kind": "iqr", "spec": spec, "detail": detail, "parameters": 0})

    add_iqr("global_iqr", global_spec)
    add_iqr("trailing_iqr", trailing_spec)
    if suppress_hold > 0:
        parent_name = suppress_family
        parent = global_spec if parent_name == "global_iqr" else trailing_spec
        alarms = [
            suppress(block_iqr_alarms(train["values"], train["labels"], view, parent), _indicator(tc["train"][view.start:view.end]), suppress_hold)
            for view in views
        ]
        detail = f"suppress {parent_name} hold={suppress_hold}"
        score = _record_blocks(rows, "iqr_tc_suppress", views, alarms, 0, "", detail, log_path)
        candidates.append(Candidate("iqr_tc_suppress", score, 0, True, False))
        frozen.append({"name": "iqr_tc_suppress", "kind": "suppress", "spec": parent, "hold": suppress_hold, "detail": detail})
    else:
        print(f"telecommand suppression kept hold 0 on {suppress_family}", flush=True)

    n_targets = len(channels)
    trained: dict[tuple[str, int, bool], dict] = {}

    def train_one(config: dict, seed: int, with_tc: bool) -> dict:
        key = (config["name"], seed, with_tc)
        if key in trained:
            return trained[key]
        values = train["values"] if not with_tc else np.hstack([train["values"], tc["train"]])
        label = config["name"] if not with_tc else config["name"] + "_tc"
        choice, alarms, epochs, mses = _train_blocks(
            derived, values, train["labels"], views, block_rows, n_targets, seed,
            {**config, "name": label}, args.use_cache, log_path,
        )
        detail = (
            f"window {config['window']} dilations {config['dilations']} hidden 16 kernel 5 "
            f"epochs/block {epochs} val_mse/block {mses} steps/epoch 2048 max_epochs 40 patience 4 "
            f"{choice_detail(choice)}"
        )
        # Parameter count is read from the final model. The block models share the architecture.
        probe, _norm, _epochs, _mse = load_or_train(
            derived / "stage2" / f"{label}_v{SELECTION_VERSION}_block{views[0].start}_seed{seed}.pt",
            values, train["labels"], views[0].start, block_rows, n_targets, seed, config["window"], config["dilations"],
        )
        count = parameter_count(probe)
        del probe
        score = _record_blocks(rows, f"{label}_seed{seed}", views, alarms, count, str(seed), detail, log_path)
        item = {
            "config": {**config, "name": label},
            "seed": seed,
            "with_tc": with_tc,
            "choice": choice,
            "detail": detail,
            "parameters": count,
            "val_f05": score,
            "values_are_tc": with_tc,
        }
        trained[key] = item
        candidates.append(Candidate(f"{label}_seed{seed}", score, count, True, True))
        return item

    seed0 = [train_one(config, 0, False) for config in CONFIGS]
    winner_config = min(seed0, key=lambda item: (-item["val_f05"], item["parameters"], item["config"]["name"]))
    print(f"walk-forward selected TCN architecture {winner_config['config']['name']}", flush=True)
    for seed in SEEDS[1:]:
        train_one(winner_config["config"], seed, False)
    tc_seed0 = None
    if tc["train"].shape[1] > 0:
        tc_seed0 = train_one(winner_config["config"], 0, True)
        if tc_seed0["val_f05"] > winner_config["val_f05"]:
            for seed in SEEDS[1:]:
                train_one(winner_config["config"], seed, True)
        else:
            print("telecommand inputs did not beat the same architecture without them; other TC seeds were not trained", flush=True)
    else:
        print("no priority>=3 telecommand columns", flush=True)

    telemanom = _telemanom_blocks(derived, train["values"], train["labels"], views, args.use_cache, log_path)
    if telemanom is not None:
        detail = (
            f"{TELEMANOM_SOURCE} license {TELEMANOM_LICENSE} archive sha256 {ARCHIVE_SHA256} "
            f"model.h5 sha256 {H5_SHA256} window {TELEMANOM_WINDOW} {choice_detail(telemanom['choice'])} "
            "Weights were trained on Mission 1 data that includes these blocks, so this mean holds out "
            "the threshold only and the model is excluded from selection. "
            f"Shipped reconstruction has {RECONSTRUCTION_ROWS} rows and was not aligned to this test."
        )
        score = _record_blocks(
            rows, "Telemanom-ESA", views, telemanom["alarms"], telemanom["parameters"], "", detail, log_path
        )
        candidates.append(Candidate("Telemanom-ESA", score, telemanom["parameters"], False, False))
        frozen.append({"name": "Telemanom-ESA", "kind": "telemanom", "choice": telemanom["choice"], "detail": detail, "parameters": telemanom["parameters"]})

    print("test pass for frozen candidates", flush=True)
    for item in frozen:
        if item["kind"] == "iqr":
            alarms = test_iqr_alarms(train["values"], train["labels"], test["values"], item["spec"])
        elif item["kind"] == "suppress":
            parent = test_iqr_alarms(train["values"], train["labels"], test["values"], item["spec"])
            alarms = suppress(parent, _indicator(tc["test"]), item["hold"])
        elif item["kind"] == "telemanom":
            joined = np.vstack([train["values"], test["values"]])
            errors, valid, _from = cached_errors(
                derived / "telemanom_esa_test_errors_v1.npz",
                telemanom["model"], telemanom["means"], telemanom["stds"], joined, len(train["values"]), max(ERROR_WINDOWS),
            )
            series_origin = max(0, len(train["values"]) - max(ERROR_WINDOWS) - TELEMANOM_WINDOW)
            fit = np.zeros(len(errors), dtype=bool)
            fit[: len(train["values"]) - series_origin] = np.all(train["labels"][series_origin:] == 0, axis=1)
            alarms = apply_error_choice(errors, valid, len(train["values"]) - series_origin, item["choice"], fit)
        else:
            raise ValueError(item["kind"])
        _score_split(
            rows, item["name"], "test", test_table.table, test["index"], alarms,
            item.get("parameters", 0), "", item["detail"], log_path, True, True,
        )
        test_alarms[item["name"]] = alarms
        print(f"{item['name']} test combined {rows[-2].f05}", flush=True)

    for item in trained.values():
        train_values = train["values"] if not item["with_tc"] else np.hstack([train["values"], tc["train"]])
        test_values = test["values"] if not item["with_tc"] else np.hstack([test["values"], tc["test"]])
        alarms, count, epochs, mse = _final_tcn_alarms(
            derived, item["config"], item["seed"], train_values, train["labels"], test_values, block_rows, item["choice"]
        )
        detail = item["detail"] + f" final model epochs {epochs} val_mse {mse} fit before the last training block"
        name = f"{item['config']['name']}_seed{item['seed']}"
        _score_split(
            rows, name, "test", test_table.table, test["index"], alarms, count, str(item["seed"]), detail, log_path, True, True
        )
        test_alarms[name] = alarms
        print(f"{name} test combined {rows[-2].f05}", flush=True)

    for family in sorted({item["config"]["name"] for item in trained.values()}):
        family_rows = [row for row in rows if row.detector.startswith(family + "_seed") and row.split == "test"]
        seeds = sorted({row.seed for row in family_rows})
        if len(seeds) < 2:
            continue
        for mode in ("combined", "anomalies"):
            scores = [float(row.f05) for row in family_rows if row.mode == mode and row.f05 is not None]
            mean, spread = _mean_spread(scores)
            hits = [row.rare_hits for row in family_rows if row.mode == mode]
            rows.append(
                ScoredRow(
                    f"{family}_mean", "test", mode, mean, None, None, None,
                    family_rows[0].rare_total, family_rows[0].anomalies, family_rows[0].parameters,
                    ";".join(seeds), f"mean of seeds; sample std {spread!r}; rare hits per seed {hits}", 0,
                )
            )

    chosen = choose_candidate(candidates)
    neural = choose_neural(candidates)
    _mark(rows, chosen.name, 1)
    if neural.name != chosen.name:
        _mark(rows, neural.name, 2)
    write_scores(derived / "mission1_lightweight_stage2_scores.csv", test_alarms[chosen.name])
    write_scores(derived / "mission1_lightweight_stage2_neural_scores.csv", test_alarms[neural.name])
    print(
        f"selected {chosen.name} walk-forward combined {chosen.val_f05!r} parameters {chosen.parameters}",
        flush=True,
    )
    print(
        f"neural target {neural.name} walk-forward combined {neural.val_f05!r} parameters {neural.parameters}",
        flush=True,
    )

    table_path = args.output_dir / "stage2_results.csv"
    table_path.write_text(render_table(rows) + "\n")
    print(f"wrote {table_path} before reference models", flush=True)

    rows.append(ScoredRow("pruned Telemanom-ESA", "test", "combined", None, None, None, None, None, None, None, "", PRUNED_REASON, 0))
    try:
        span_start = max(0, views[0].start - max(ERROR_WINDOWS))
        context_start = max(0, span_start - CHRONOS_CONTEXT)
        joined = np.vstack([train["values"], test["values"]])
        chronos = run_chronos(joined[context_start:], len(test["index"]), derived / "chronos2_small_v2.npz")
        if chronos["status"] != "ran":
            rows.append(
                ScoredRow(
                    "Chronos-2", "test", "combined", None, None, None, None, None, None, None, "",
                    "not_run " + chronos["reason"], 0,
                )
            )
        else:
            errors = chronos["errors"]
            valid = chronos["valid"]
            bundles = [_bundle(errors, valid, context_start, view, train["labels"]) for view in views]
            choice_path = derived / "stage2" / "chronos2_small_v2.threshold.json"
            choice = load_choice(choice_path) if args.use_cache and choice_path.exists() else search_error_thresholds(bundles, views, log_path)
            if not choice_path.exists():
                save_choice(choice_path, choice)
            block_alarms = [
                apply_error_choice(bundle[0], bundle[1], view.start - context_start, choice, bundle[2])
                for bundle, view in zip(bundles, views)
            ]
            detail = chronos["reason"] + " " + choice_detail(choice) + " Point forecast is the quantile closest to 0.5. Not an on-board candidate."
            _record_blocks(rows, "Chronos-2-small", views, block_alarms, 0, "", detail, log_path)
            fit = np.zeros(len(errors), dtype=bool)
            train_local = len(train["values"]) - context_start
            fit[:train_local] = np.all(train["labels"][context_start:] == 0, axis=1)
            alarms = apply_error_choice(errors, valid, train_local, choice, fit)
            _score_split(
                rows, "Chronos-2-small", "test", test_table.table, test["index"], alarms, 0, "", detail, log_path, True, True
            )
            print(f"Chronos-2-small test combined {rows[-2].f05}", flush=True)
    except Exception as exc:
        rows.append(
            ScoredRow(
                "Chronos-2", "test", "combined", None, None, None, None, None, None, None, "",
                "not_run " + str(exc), 0,
            )
        )
        print(f"chronos not run: {exc}", flush=True)

    table = render_table(rows)
    print(table, flush=True)
    table_path.write_text(table + "\n")
    print(f"wrote {table_path}", flush=True)
    print(f"GATE_OK {gate_ok}", flush=True)
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
