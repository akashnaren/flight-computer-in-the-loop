"""Audit Stages 1–4 and write the final summary plus a score-file artifact.

Usage:
    python -m pipeline.stage5 --data-dir data --no-download

The command re-scores the Stage 1 Global STD5 gate, checks that the
committed stage tables still agree, writes ``results/final_summary.csv``,
and writes a headerless 0/1 score file for the Stage 2 selected detector.
It does not upload or submit that file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

from eval.contract import check_scores, read_scores, write_scores
from models.global_std import fit_means_stds, predict
from models.iqr import IQRSpec
from pipeline.mission import MISSION1
from pipeline.stage1 import load_prepared
from pipeline.stage2 import GATE_COMBINED, ensure_extracted
from pipeline.stage2_score import build_blocks, rows_for_alarms
from pipeline.stage2_search import test_iqr_alarms
from pipeline.stage4 import ELF, firmware_ram, load_segment_flags


ROOT = Path(__file__).resolve().parents[1]
TEST_ROWS = 7364161
N_CHANNELS = 6
CHANNEL_ORDER = tuple(MISSION1.lightweight_channels)
TRAILING_IQR = IQRSpec(scope="sum", alpha=6.0, beta=6.0, window=20160, post_k=1, post_extend=2)
SUBMISSION_NAME = "mission1_lightweight_kaggle_submission.csv"

STAGE_TABLES = (
    "stage1_baselines.csv",
    "stage1_sanity.csv",
    "stage2_results.csv",
    "stage3_results.csv",
    "stage4_results.csv",
)

SUMMARY_DETECTORS = (
    ("Global STD5", "stage1_baselines.csv", "stage 1 gate"),
    ("trailing_iqr", "stage2_results.csv", "stage 2 selected detector"),
    ("Telemanom-ESA", "stage2_results.csv", "published weights, causal threshold"),
    ("Chronos-2-small", "stage2_results.csv", "offline reference, not on-board"),
    ("tcn_w253_seed0", "stage2_results.csv", "fp32 TCN, stage 3 neural target"),
    ("tcn_w253_seed0_fp32", "stage3_results.csv", "fp32 TCN reproduced in stage 3"),
    ("tcn_int8_ptq", "stage3_results.csv", "int8 PTQ TCN"),
    ("tcn_int4_weights", "stage3_results.csv", "int4 weights, int8 activations"),
    ("tcn_int8_qemu", "stage4_results.csv", "QEMU RV32IM int8 TCN"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def stage_csv_paths(results_dir: Path) -> dict[str, Path]:
    found = {}
    missing = []
    for name in STAGE_TABLES:
        path = results_dir / name
        if path.is_file():
            found[name] = path
        else:
            missing.append(name)
    extra = sorted(
        path.name
        for path in results_dir.glob("stage*_results.csv")
        if path.name not in STAGE_TABLES
    )
    extra.extend(
        sorted(
            path.name
            for path in results_dir.glob("stage1_*.csv")
            if path.name not in STAGE_TABLES
        )
    )
    if missing:
        raise FileNotFoundError(f"missing stage tables: {missing}")
    if extra:
        raise ValueError(f"unexpected stage tables: {extra}")
    return found


def _test_row(rows: list[dict[str, str]], detector: str, mode: str) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row.get("detector") == detector and row.get("split") == "test" and row.get("mode") == mode
    ]
    if len(matches) != 1:
        raise ValueError(f"{detector} {mode} test rows: {len(matches)}")
    return matches[0]


def _float(row: dict[str, str], key: str) -> float:
    text = row.get(key, "")
    if text == "":
        raise ValueError(f"empty {key} on {row.get('detector')} {row.get('mode')}")
    return float(text)


def check_stage_tables(results_dir: Path) -> dict[str, str]:
    """Return the Global STD5 combined scores found in each stage table."""
    paths = stage_csv_paths(results_dir)
    baselines = read_csv_rows(paths["stage1_baselines.csv"])
    std5 = [row for row in baselines if row["baseline"] == "Global STD5" and row["mode"] == "combined"]
    if len(std5) != 1:
        raise ValueError("stage1_baselines.csv needs one Global STD5 combined row")
    stage1_ours = std5[0]["ours"]
    if not GATE_COMBINED_TEXT.startswith(stage1_ours):
        raise ValueError(f"stage1 Global STD5 combined {stage1_ours} does not match {GATE_COMBINED}")

    sanity = read_csv_rows(paths["stage1_sanity.csv"])
    names = {row["sanity"] for row in sanity}
    if names != {"all_zeros", "all_ones", "exact_copy"}:
        raise ValueError(f"stage1_sanity.csv rows are {sorted(names)}")

    found = {"stage1_baselines.csv": stage1_ours}
    tables = {
        "stage2_results.csv": read_csv_rows(paths["stage2_results.csv"]),
        "stage3_results.csv": read_csv_rows(paths["stage3_results.csv"]),
        "stage4_results.csv": read_csv_rows(paths["stage4_results.csv"]),
    }
    for name, rows in tables.items():
        gate = _test_row(rows, "Global STD5", "combined")
        value = _float(gate, "f05")
        if value != GATE_COMBINED:
            raise ValueError(f"{name} Global STD5 combined {value!r} != {GATE_COMBINED!r}")
        found[name] = repr(value)

    stage2 = tables["stage2_results.csv"]
    selected = [
        row
        for row in stage2
        if row.get("detector") == "trailing_iqr" and row.get("split") == "test" and row.get("selected") == "1"
    ]
    if len(selected) != 2:
        raise ValueError("stage2 trailing_iqr is not the selected test detector")

    stage3_int8 = _float(_test_row(tables["stage3_results.csv"], "tcn_int8_ptq", "combined"), "f05")
    stage4_qemu = _float(_test_row(tables["stage4_results.csv"], "tcn_int8_qemu", "combined"), "f05")
    if stage3_int8 != stage4_qemu:
        raise ValueError(f"stage3 int8 {stage3_int8!r} != stage4 QEMU {stage4_qemu!r}")
    stage2_fp32 = _float(_test_row(stage2, "tcn_w253_seed0", "combined"), "f05")
    stage3_fp32 = _float(_test_row(tables["stage3_results.csv"], "tcn_w253_seed0_fp32", "combined"), "f05")
    if stage2_fp32 != stage3_fp32:
        raise ValueError(f"stage2 fp32 {stage2_fp32!r} != stage3 fp32 {stage3_fp32!r}")
    return found


GATE_COMBINED_TEXT = repr(GATE_COMBINED)


def submission_issues(
    path: Path,
    n_rows: int,
    n_channels: int,
    channels: tuple[str, ...],
) -> list[str]:
    issues: list[str] = []
    if channels != CHANNEL_ORDER:
        issues.append(f"channel order {channels} != {CHANNEL_ORDER}")
    if n_channels != N_CHANNELS:
        issues.append(f"channel count {n_channels} != {N_CHANNELS}")
    text = path.read_text()
    if text.startswith("id,") or "channel_" in text.splitlines()[0]:
        issues.append("file has a header")
    lines = text.splitlines()
    if len(lines) != n_rows:
        issues.append(f"row count {len(lines)} != {n_rows}")
    try:
        scores = read_scores(path)
        check_scores(scores, n_rows, n_channels)
    except ValueError as exc:
        issues.append(str(exc))
        return issues
    alarms = int(scores.sum())
    if alarms <= 0:
        issues.append("alarm count is 0")
    if alarms >= scores.size:
        issues.append("every cell is an alarm")
    return issues


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    header = [
        "item",
        "kind",
        "combined_f05",
        "anomalies_f05",
        "rare_hits",
        "rare_total",
        "parameters",
        "source",
        "notes",
    ]
    lines = [",".join(header)]
    for row in rows:
        cells = [row.get(key, "").replace(",", ";") for key in header]
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n")


def _summary_from_tables(results_dir: Path) -> list[dict[str, str]]:
    tables = {name: read_csv_rows(results_dir / name) for name in STAGE_TABLES if name.endswith("_results.csv")}
    tables["stage1_baselines.csv"] = read_csv_rows(results_dir / "stage1_baselines.csv")
    summary: list[dict[str, str]] = []
    baselines = tables["stage1_baselines.csv"]
    combined = next(row for row in baselines if row["baseline"] == "Global STD5" and row["mode"] == "combined")
    anomalies = next(row for row in baselines if row["baseline"] == "Global STD5" and row["mode"] == "anomalies")
    gate2 = _test_row(tables["stage2_results.csv"], "Global STD5", "combined")
    gate2a = _test_row(tables["stage2_results.csv"], "Global STD5", "anomalies")
    summary.append(
        {
            "item": "Global STD5",
            "kind": "detector",
            "combined_f05": repr(_float(gate2, "f05")),
            "anomalies_f05": repr(_float(gate2a, "f05")),
            "rare_hits": gate2["rare_hits"],
            "rare_total": gate2["rare_total"],
            "parameters": "0",
            "source": "stage1+stage2",
            "notes": f"stage1 printed {combined['ours']} / {anomalies['ours']}; gate {GATE_COMBINED}",
        }
    )
    for detector, source, notes in SUMMARY_DETECTORS:
        if detector == "Global STD5":
            continue
        rows = tables[source]
        combined_row = _test_row(rows, detector, "combined")
        anomalies_row = _test_row(rows, detector, "anomalies")
        summary.append(
            {
                "item": detector,
                "kind": "detector",
                "combined_f05": combined_row["f05"],
                "anomalies_f05": anomalies_row["f05"],
                "rare_hits": combined_row["rare_hits"],
                "rare_total": combined_row["rare_total"],
                "parameters": combined_row["parameters"],
                "source": source,
                "notes": notes,
            }
        )
    return summary


def _build_firmware() -> None:
    subprocess.run(["make", "-C", str(ROOT / "emulator"), "host", "riscv"], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit Stages 1-4 and write the final summary.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-grid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    print("checking committed stage tables", flush=True)
    gates = check_stage_tables(args.output_dir)
    for name, value in gates.items():
        print(f"TABLE {name} Global STD5 combined {value}", flush=True)

    print("building firmware", flush=True)
    _build_firmware()
    ram = firmware_ram(ELF)
    flags = load_segment_flags(ELF)
    rwx = [flag for flag in flags if "W" in flag and "E" in flag]
    print(
        f"RAM tcn_state {ram['tcn_state']} iqr_state {ram['iqr_state']} "
        f"tcn_only_static_ram {ram['tcn_only_static_ram']} "
        f"combined_static_ram {ram['combined_static_ram']}",
        flush=True,
    )
    print(f"LOAD_FLAGS {' '.join(flags)} rwx_segments {len(rwx)}", flush=True)

    mission_dir = ensure_extracted(args.data_dir, download=args.download)
    prepared, labels = load_prepared(
        mission_dir, args.data_dir / "derived" / "mission1_lightweight_v1.npz", args.use_cache, args.full_grid
    )
    train = prepared["train"]
    test = prepared["test"]
    channels = tuple(train["channels"])
    if channels != CHANNEL_ORDER:
        raise ValueError(f"channels are {channels}, expected {CHANNEL_ORDER}")
    derived = args.data_dir / "derived"
    log_path = derived / "stage5_affiliation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("scoring Global STD5 gate", flush=True)
    means, stds = fit_means_stds(train["values"], train["labels"])
    std_alarms = predict(test["values"], means, stds, tol=5.0)
    test_table = build_blocks(labels, test["index"], list(channels), [(0, len(test["index"]))])[0]
    gate_rows = rows_for_alarms(
        "Global STD5",
        "test",
        test_table.table,
        test["index"],
        std_alarms,
        0,
        "0",
        "stage 1 gate, tol=5",
        log_path,
        True,
        True,
    )
    gate_combined = float(gate_rows[0].f05)
    gate_ok = gate_combined == GATE_COMBINED
    print(f"GATE Global STD5 combined {gate_combined!r} expected {GATE_COMBINED!r} ok {gate_ok}", flush=True)

    print("scoring trailing IQR for the score-file artifact", flush=True)
    alarms = test_iqr_alarms(train["values"], train["labels"], test["values"], TRAILING_IQR)
    check_scores(alarms, len(test["index"]), len(channels))
    submission = derived / SUBMISSION_NAME
    write_scores(submission, alarms)
    issues = submission_issues(submission, TEST_ROWS, N_CHANNELS, channels)
    digest = sha256_file(submission)
    alarm_count = int(alarms.sum())
    print(
        f"SUBMISSION path {submission} rows {alarms.shape[0]} channels {alarms.shape[1]} "
        f"alarms {alarm_count} sha256 {digest} issues {issues}",
        flush=True,
    )

    iqr_rows = rows_for_alarms(
        "trailing_iqr",
        "test",
        test_table.table,
        test["index"],
        alarms,
        0,
        "0",
        "stage 5 artifact; trailing IQR selected in stage 2",
        log_path,
        True,
        True,
    )
    expected = _float(_test_row(read_csv_rows(args.output_dir / "stage2_results.csv"), "trailing_iqr", "combined"), "f05")
    iqr_ok = float(iqr_rows[0].f05) == expected
    print(
        f"ARTIFACT trailing_iqr combined {iqr_rows[0].f05} expected {expected!r} ok {iqr_ok}",
        flush=True,
    )

    summary = _summary_from_tables(args.output_dir)
    summary.append(
        {
            "item": "Renode parity",
            "kind": "check",
            "combined_f05": "",
            "anomalies_f05": "",
            "rare_hits": "",
            "rare_total": "",
            "parameters": "",
            "source": "docs/design/stage4.md",
            "notes": "stage 4 recorded RENODE_HEAD_MISMATCH 0 of 600000 on five 20000-row int8 slices",
        }
    )
    summary.append(
        {
            "item": "firmware_ram",
            "kind": "footprint",
            "combined_f05": "",
            "anomalies_f05": "",
            "rare_hits": "",
            "rare_total": "",
            "parameters": "",
            "source": "emulator/out/stage4_rv32.elf",
            "notes": (
                f"tcn_only_static_ram {ram['tcn_only_static_ram']}; "
                f"combined_static_ram {ram['combined_static_ram']}; "
                f"LOAD {' '.join(flags)}"
            ),
        }
    )
    summary.append(
        {
            "item": "kaggle_submission",
            "kind": "artifact",
            "combined_f05": repr(float(iqr_rows[0].f05)),
            "anomalies_f05": repr(float(iqr_rows[1].f05)),
            "rare_hits": str(iqr_rows[0].rare_hits),
            "rare_total": str(iqr_rows[0].rare_total),
            "parameters": "0",
            "source": str(submission),
            "notes": (
                f"headerless {TEST_ROWS}x{N_CHANNELS}; alarms {alarm_count}; "
                f"sha256 {digest}; not uploaded"
            ),
        }
    )
    summary_path = args.output_dir / "final_summary.csv"
    write_summary(summary_path, summary)
    print(summary_path.read_text(), end="", flush=True)
    print(f"wrote {summary_path}", flush=True)
    print(f"GATE_OK {gate_ok}", flush=True)
    print(f"TABLES_OK True", flush=True)
    print(f"SUBMISSION_OK {not issues and iqr_ok}", flush=True)
    print(f"PHDRS_OK {not rwx and flags == ['R E', 'RW']}", flush=True)
    ok = gate_ok and not issues and iqr_ok and not rwx
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
