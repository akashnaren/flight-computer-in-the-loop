"""Quantize the stage 2 neural target and score every variant.

Usage:
    python -m pipeline.stage3 --data-dir data

The float model is ``tcn_w253_seed0``. Calibration uses nominal training
rows only. Scoring uses unmodified ``ESAScores``. The stage 1 gate is
checked first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from eval.contract import write_scores
from models.forecaster import CausalForecaster, absolute_errors, parameter_count
from models.global_std import fit_means_stds, predict
from pipeline.mission import MISSION1
from pipeline.stage1 import load_prepared
from pipeline.stage2 import GATE_COMBINED, ensure_extracted
from pipeline.stage2_score import build_blocks, rows_for_alarms
from pipeline.stage2_search import FrozenError, apply_error_choice
from pipeline.stage2_table import ScoredRow, render_table
from pipeline.stage2_tcn import _masks, load_or_train
from pipeline.walkforward import block_length
from quantization.build import graph_from_model
from quantization.export_c import write_iqr_header, write_tcn_header
from quantization.fakequant import fakequant_absolute_errors
from quantization.footprint import peak_ram_bytes, weight_bytes_fp32, weight_bytes_int4, weight_bytes_int8
from quantization.integer import integer_absolute_errors_sequence
from quantization.params import INT4_QMAX, INT8_QMAX
from quantization.qat import train_qat


NEURAL_NAME = "tcn_w253_seed0"
WINDOW = 253
DILATIONS = (1, 2, 4, 8, 16, 32)
SEED = 0
STAGE2_FLOAT_COMBINED = 0.023397074243605164
STAGE2_FLOAT_ANOMALIES = 0.003681925329386188
STAGE2_FLOAT_RARE = 22
TRAILING_COMBINED = 0.5437977117460051
TRAILING_ANOMALIES = 0.22461676276390555
TRAILING_RARE = 17
STD5_COMBINED = 0.25268680372486935
STD5_ANOMALIES = 0.21136388870820877
STD5_RARE = 4
TELEMANOM_COMBINED = 0.08185802571735683
TELEMANOM_ANOMALIES = 0.013808248994046422
TELEMANOM_RARE = 27
CHRONOS_COMBINED = 0.040161155528262237
CHRONOS_ANOMALIES = 0.00851939840183502
CHRONOS_RARE = 31
# Stage 2 walk-forward choice for tcn_w253_seed0. Levels are refit per variant.
THRESHOLD = FrozenError("static", 0.9995, None, None, None, None, 3, 10, 0.0)
QAT_DROP = 0.0  # any drop in combined F0.5 versus the measured float model


def _fit_mask(n_train: int, block_rows: int, window: int) -> np.ndarray:
    mask = np.zeros(n_train, dtype=bool)
    mask[window : n_train - block_rows] = True
    return mask


def _score_variant(rows, name, table, index, alarms, parameters, detail, log_path):
    produced = rows_for_alarms(
        name, "test", table, index, alarms, parameters, "0", detail, log_path, True, True
    )
    rows.extend(produced)
    print(
        f"{name} combined {produced[0].f05} anomalies {produced[1].f05} "
        f"rare {produced[0].rare_hits}/{produced[0].rare_total}",
        flush=True,
    )
    return produced


def _alarms_from_errors(errors, valid, n_train, train_labels):
    fit = np.zeros(len(errors), dtype=bool)
    fit[:n_train] = np.all(train_labels == 0, axis=1)
    return apply_error_choice(errors, valid, n_train, THRESHOLD, fit)


def _drop(baseline: float, score: float) -> float:
    return float(baseline) - float(score)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantize tcn_w253_seed0 and score int8/int4 variants.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-grid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-qat", action="store_true")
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
    log_path = derived / "stage3_affiliation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    header_dir = Path("quantization") / "headers"

    print("scoring Global STD5 gate", flush=True)
    means, stds = fit_means_stds(train["values"], train["labels"])
    std_alarms = predict(test["values"], means, stds, tol=5.0)
    test_table = build_blocks(labels, test["index"], channels, [(0, len(test["index"]))])[0]
    rows: list[ScoredRow] = []
    gate_rows = _score_variant(
        rows, "Global STD5", test_table.table, test["index"], std_alarms, 0, "stage 1 gate, tol=5", log_path
    )
    gate_combined = float(gate_rows[0].f05)
    gate_ok = gate_combined == GATE_COMBINED
    print(f"GATE Global STD5 combined {gate_combined!r} expected {GATE_COMBINED!r} ok {gate_ok}", flush=True)

    block_rows = block_length(train["index"], MISSION1.validation_start, MISSION1.test_split)
    weight_path = derived / "stage2" / f"tcn_w253_v2_final_seed{SEED}.pt"
    model, norm, epochs, mse = load_or_train(
        weight_path,
        train["values"],
        train["labels"],
        len(train["values"]),
        block_rows,
        len(channels),
        SEED,
        WINDOW,
        DILATIONS,
    )
    count = parameter_count(model)
    print(f"float model params {count} epochs {epochs} val_mse {mse}", flush=True)
    joined = np.vstack([train["values"], test["values"]])
    n_train = len(train["values"])
    float_errors, float_valid = absolute_errors(model, joined, norm, WINDOW, batch_size=8192)
    float_alarms = _alarms_from_errors(float_errors, float_valid, n_train, train["labels"])
    write_scores(derived / "mission1_lightweight_stage3_float_scores.csv", float_alarms)
    float_scored = _score_variant(
        rows,
        "tcn_w253_seed0_fp32",
        test_table.table,
        test["index"],
        float_alarms,
        count,
        f"window {WINDOW} dilations {DILATIONS} epochs {epochs} val_mse {mse} static q=0.9995 k=3 ext=10",
        log_path,
    )
    float_combined = float(float_scored[0].f05)
    float_anomalies = float(float_scored[1].f05)

    fit_mask = _fit_mask(n_train, block_rows, WINDOW)
    graph8 = graph_from_model(
        model, norm, train["values"], train["labels"], WINDOW, fit_mask, INT8_QMAX, INT8_QMAX, DILATIONS, SEED
    )
    print(
        f"int8 PTQ calibration windows {graph8.calibration_rows} "
        f"input_scale {graph8.input_scale.scale} head_scale {graph8.head.output_scale.scale}",
        flush=True,
    )
    ptq_errors, ptq_valid = integer_absolute_errors_sequence(graph8, joined, WINDOW)
    ptq_alarms = _alarms_from_errors(ptq_errors, ptq_valid, n_train, train["labels"])
    ptq_scored = _score_variant(
        rows, "tcn_int8_ptq", test_table.table, test["index"], ptq_alarms, count,
        f"symmetric per-channel weights, per-tensor activations, qmax 127, calibration windows {graph8.calibration_rows}",
        log_path,
    )

    fake_errors, fake_valid = fakequant_absolute_errors(model, graph8, joined, WINDOW, batch_size=4096)
    fake_alarms = _alarms_from_errors(fake_errors, fake_valid, n_train, train["labels"])
    alarm_mismatch = int(np.sum(ptq_alarms != fake_alarms))
    print(f"int8 PTQ integer vs fake-quant alarm mismatches {alarm_mismatch} of {ptq_alarms.size}", flush=True)
    max_abs_err = float(np.max(np.abs(ptq_errors[n_train:] - float_errors[n_train:])))
    print(f"int8 PTQ max abs forecast error vs fp32 {max_abs_err}", flush=True)

    qat_graph = graph8
    qat_model = model
    qat_alarms = ptq_alarms
    qat_errors = ptq_errors
    qat_scored = ptq_scored
    ptq_drop = _drop(float_combined, float(ptq_scored[0].f05))
    ran_qat = False
    if (not args.skip_qat) and ptq_drop > QAT_DROP:
        print(f"PTQ combined drop {ptq_drop}; running QAT with the stage 2 recipe", flush=True)
        qat_model = CausalForecaster(model.n_in, model.n_out, 16, 5, DILATIONS)
        qat_model.load_state_dict(model.state_dict())
        qat_model.eval()
        fit, watched = _masks(n_train, n_train, block_rows, WINDOW)
        qat_model, history = train_qat(
            qat_model, graph8, train["values"], train["labels"], fit, watched, len(channels), SEED, WINDOW
        )
        qat_path = derived / "stage3" / "tcn_w253_seed0_qat.pt"
        qat_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": qat_model.state_dict()}, qat_path)
        qat_graph = graph_from_model(
            qat_model, norm, train["values"], train["labels"], WINDOW, fit_mask, INT8_QMAX, INT8_QMAX, DILATIONS, SEED
        )
        qat_errors, qat_valid = integer_absolute_errors_sequence(qat_graph, joined, WINDOW)
        qat_alarms = _alarms_from_errors(qat_errors, qat_valid, n_train, train["labels"])
        qat_scored = _score_variant(
            rows, "tcn_int8_qat", test_table.table, test["index"], qat_alarms, count,
            f"QAT epochs {history.epochs} val_mse {history.best_val_mse} stage 2 recipe",
            log_path,
        )
        ran_qat = True
        max_abs_err_qat = float(np.max(np.abs(qat_errors[n_train:] - float_errors[n_train:])))
        print(f"int8 QAT max abs forecast error vs fp32 {max_abs_err_qat}", flush=True)
    else:
        print(f"PTQ combined drop {ptq_drop}; QAT not required", flush=True)
        max_abs_err_qat = max_abs_err

    deploy_model = qat_model if ran_qat else model
    deploy_graph = qat_graph if ran_qat else graph8
    graph4w = graph_from_model(
        deploy_model, norm, train["values"], train["labels"], WINDOW, fit_mask, INT8_QMAX, INT4_QMAX, DILATIONS, SEED
    )
    int4_errors, int4_valid = integer_absolute_errors_sequence(graph4w, joined, WINDOW)
    int4_alarms = _alarms_from_errors(int4_errors, int4_valid, n_train, train["labels"])
    int4_scored = _score_variant(
        rows, "tcn_int4_weights", test_table.table, test["index"], int4_alarms, count,
        "int4 per-channel weights qmax 7, int8 activations",
        log_path,
    )
    max_abs_err_int4 = float(np.max(np.abs(int4_errors[n_train:] - float_errors[n_train:])))
    print(f"int4 weights max abs forecast error vs fp32 {max_abs_err_int4}", flush=True)

    graph4a = graph_from_model(
        deploy_model, norm, train["values"], train["labels"], WINDOW, fit_mask, INT4_QMAX, INT4_QMAX, DILATIONS, SEED
    )
    int4a_errors, int4a_valid = integer_absolute_errors_sequence(graph4a, joined, WINDOW)
    int4a_alarms = _alarms_from_errors(int4a_errors, int4a_valid, n_train, train["labels"])
    int4a_scored = _score_variant(
        rows, "tcn_int4_weights_acts", test_table.table, test["index"], int4a_alarms, count,
        "int4 weights and int4 activations, qmax 7",
        log_path,
    )
    max_abs_err_int4a = float(np.max(np.abs(int4a_errors[n_train:] - float_errors[n_train:])))
    print(f"int4 weights+acts max abs forecast error vs fp32 {max_abs_err_int4a}", flush=True)

    # Thresholds for the header come from the deployed int8 graph.
    fit_nominal = np.zeros(len(joined), dtype=bool)
    fit_nominal[:n_train] = np.all(train["labels"] == 0, axis=1)
    deploy_errors = qat_errors if ran_qat else ptq_errors
    deploy_valid = ptq_valid if not ran_qat else qat_valid
    mask = fit_nominal & deploy_valid
    levels = np.quantile(deploy_errors[mask], 0.9995, axis=0)
    write_tcn_header(header_dir / "tcn_int8.h", deploy_graph, levels, 3, 10, pack4=False)
    write_tcn_header(header_dir / "tcn_int4.h", graph4w, np.quantile(int4_errors[fit_nominal & int4_valid], 0.9995, axis=0), 3, 10, pack4=True)
    write_iqr_header(header_dir / "trailing_iqr.h", 20160, 6.0, 6.0, 1, 2, 6)
    print(f"wrote headers under {header_dir}", flush=True)

    ram = peak_ram_bytes(deploy_graph)
    print(
        f"footprint params {count} fp32_bytes {weight_bytes_fp32(model)} "
        f"int8_bytes {weight_bytes_int8(deploy_graph)} int4_bytes {weight_bytes_int4(graph4w)} "
        f"peak_ram {ram}",
        flush=True,
    )
    print(
        f"X int8_ptq combined {_drop(STAGE2_FLOAT_COMBINED, float(ptq_scored[0].f05))} "
        f"anomalies {_drop(STAGE2_FLOAT_ANOMALIES, float(ptq_scored[1].f05))}",
        flush=True,
    )
    if ran_qat:
        print(
            f"X int8_qat combined {_drop(STAGE2_FLOAT_COMBINED, float(qat_scored[0].f05))} "
            f"anomalies {_drop(STAGE2_FLOAT_ANOMALIES, float(qat_scored[1].f05))}",
            flush=True,
        )
    print(
        f"X int4w combined {_drop(STAGE2_FLOAT_COMBINED, float(int4_scored[0].f05))} "
        f"anomalies {_drop(STAGE2_FLOAT_ANOMALIES, float(int4_scored[1].f05))}",
        flush=True,
    )
    print(
        f"float gap trailing combined {_drop(TRAILING_COMBINED, float_combined)} "
        f"anomalies {_drop(TRAILING_ANOMALIES, float_anomalies)}",
        flush=True,
    )
    print(
        f"float gap STD5 combined {_drop(STD5_COMBINED, float_combined)} "
        f"anomalies {_drop(STD5_ANOMALIES, float_anomalies)}",
        flush=True,
    )
    print(
        f"float gap Telemanom combined {_drop(TELEMANOM_COMBINED, float_combined)} "
        f"anomalies {_drop(TELEMANOM_ANOMALIES, float_anomalies)}",
        flush=True,
    )
    print(
        f"float gap Chronos-2-small combined {_drop(CHRONOS_COMBINED, float_combined)} "
        f"anomalies {_drop(CHRONOS_ANOMALIES, float_anomalies)}",
        flush=True,
    )

    table = render_table(rows)
    table_path = args.output_dir / "stage3_results.csv"
    table_path.write_text(table + "\n")
    print(table, flush=True)
    print(f"wrote {table_path}", flush=True)
    print(f"GATE_OK {gate_ok}", flush=True)
    print(f"ALARM_PARITY_MISMATCH {alarm_mismatch}", flush=True)
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
