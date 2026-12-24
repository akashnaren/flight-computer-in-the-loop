"""Run the quantized detector on an emulated RISC-V flight-computer stand-in.

Usage:
    python -m pipeline.stage4 --data-dir data

The integer TCN is the Stage 3 graph in ``quantization/headers``. The
binary is a static-allocation RV32IM image. QEMU RISC-V is the required
emulator. Renode ``riscv_virt`` is used when that install is present.
RISC-V is a stand-in; ESA flight heritage is SPARC LEON.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from eval.contract import write_scores
from models.global_std import fit_means_stds, predict
from models.postprocess import apply_postprocess
from pipeline.mission import MISSION1
from pipeline.stage1 import load_prepared
from pipeline.stage2 import GATE_COMBINED, ensure_extracted
from pipeline.stage2_score import build_blocks, rows_for_alarms
from pipeline.stage2_table import render_table
from pipeline.stage4_headers import f64_payload, graph_from_header
from pipeline.stage4_link import find_renode, open_qemu, open_renode, write_bulk_blob
from quantization.integer import dequant_forecast, integer_forward_sequence


ROOT = Path(__file__).resolve().parents[1]
HEADER_DIR = ROOT / "quantization" / "headers"
ELF = ROOT / "emulator" / "out" / "stage4_rv32.elf"
WINDOW = 253
POST_K = 3
POST_EXTEND = 10
QUANTILE = 0.9995
SLICE = 20000
CADENCE_S = 30.0
CLOCKS_HZ = (50_000_000, 100_000_000)
STAGE3_INT8_COMBINED = 0.13213662427737718
STAGE3_INT8_ANOMALIES = 0.0628360107766549
STAGE3_INT8_RARE = 6


def _build() -> None:
    subprocess.run(["make", "-C", str(ROOT / "emulator"), "host", "riscv"], check=True)


IQR_BSS_SYMBOLS = (
    "g_ring",
    "g_sorted",
    "g_count",
    "g_pos",
    "g_hist",
    "g_hist_pos",
    "g_extend_left",
)
TCN_BSS_SYMBOLS = ("g_tcn",)


def _elf_sections(elf: Path) -> dict[str, int]:
    text = subprocess.check_output(["riscv64-unknown-elf-size", "-A", str(elf)], text=True)
    sizes = {".text": 0, ".rodata": 0, ".data": 0, ".bss": 0}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in sizes:
            sizes[parts[0]] = int(parts[1])
    return sizes


def elf_symbol_sizes(elf: Path) -> dict[str, int]:
    text = subprocess.check_output(["riscv64-unknown-elf-nm", "-S", str(elf)], text=True)
    sizes: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4:
            sizes[parts[3]] = int(parts[1], 16)
        elif len(parts) == 3:
            sizes[parts[2]] = 0
    return sizes


def firmware_ram(elf: Path) -> dict[str, int]:
    """Static RAM of the combined image, plus TCN-only and IQR BSS."""
    sections = _elf_sections(elf)
    symbols = elf_symbol_sizes(elf)
    combined = sections[".data"] + sections[".bss"]
    tcn_state = sum(symbols.get(name, 0) for name in TCN_BSS_SYMBOLS)
    iqr_state = sum(symbols.get(name, 0) for name in IQR_BSS_SYMBOLS)
    return {
        "text": sections[".text"],
        "rodata": sections[".rodata"],
        "data": sections[".data"],
        "bss": sections[".bss"],
        "combined_static_ram": combined,
        "tcn_state": tcn_state,
        "iqr_state": iqr_state,
        "tcn_only_static_ram": combined - iqr_state,
    }


def load_segment_flags(elf: Path) -> list[str]:
    text = subprocess.check_output(["riscv64-unknown-elf-readelf", "-l", str(elf)], text=True)
    flags: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == "LOAD" and len(parts) >= 8:
            flags.append(" ".join(parts[6:-1]))
    return flags


def _errors_from_heads(graph, values: np.ndarray, heads: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_rows = len(values)
    errors = np.zeros((n_rows, graph.n_out), dtype=np.float64)
    valid = np.zeros(n_rows, dtype=bool)
    if n_rows <= graph.window:
        return errors, valid
    predicted = dequant_forecast(graph, heads[:-1])
    errors[1:] = np.abs(values[1:, : graph.n_out] - predicted)
    valid[graph.window :] = True
    errors[: graph.window] = 0.0
    return errors, valid


def _alarms(errors, valid, n_train, train_labels, thresholds) -> np.ndarray:
    raw = ((errors[n_train:] > thresholds) & valid[n_train:, None]).astype(np.uint8)
    return apply_postprocess(raw, POST_K, POST_EXTEND)


def _slice_bounds(n_train: int, n_test: int) -> list[tuple[str, int, int]]:
    n = n_train + n_test
    mid_train = max(0, n_train // 2 - SLICE // 2)
    mid_test = n_train + max(0, n_test // 2 - SLICE // 2)
    return [
        ("train_start", 0, min(SLICE, n)),
        ("train_mid", mid_train, min(mid_train + SLICE, n)),
        ("test_start", n_train, min(n_train + SLICE, n)),
        ("test_mid", mid_test, min(mid_test + SLICE, n)),
        ("test_end", max(0, n - SLICE), n),
    ]


def _ram_mb(samples: np.ndarray) -> int:
    ram_mb = 256
    # virt RAM starts at 0x80000000. The blob is loaded at 0x82000000.
    needed = 32 + (4 + samples.shape[0] * 6 * 8) / (1024 * 1024)
    while ram_mb < needed + 256:
        ram_mb *= 2
    return ram_mb


def _run_bulk(link, n_rows: int, graph, pack4: bool) -> tuple[np.ndarray, int, int]:
    link.ping()
    link.load(pack4)
    link.set_f64(f64_payload(graph))
    link.reset()
    return link.bulk_ram(n_rows)


def _qemu_heads(samples: np.ndarray, graph, pack4: bool, port: int) -> tuple[np.ndarray, int, int]:
    blob = ROOT / "data" / "derived" / "stage4_bulk.bin"
    write_bulk_blob(blob, samples)
    link, _qemu = open_qemu(ELF, port, bulk_blob=blob, ram_mb=_ram_mb(samples))
    try:
        return _run_bulk(link, int(samples.shape[0]), graph, pack4)
    finally:
        link.close()


def _renode_heads(samples: np.ndarray, graph, pack4: bool, port: int) -> tuple[np.ndarray, int, int]:
    blob = ROOT / "data" / "derived" / "stage4_bulk.bin"
    write_bulk_blob(blob, samples)
    link, _renode = open_renode(ELF, port, blob)
    try:
        return _run_bulk(link, int(samples.shape[0]), graph, pack4)
    finally:
        link.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emulate Stage 3 integer inference on QEMU RISC-V.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--full-grid", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    print("building firmware", flush=True)
    _build()
    ram = firmware_ram(ELF)
    flags = load_segment_flags(ELF)
    print(
        f"ELF .text {ram['text']} .rodata {ram['rodata']} "
        f".data {ram['data']} .bss {ram['bss']} static_ram {ram['combined_static_ram']}",
        flush=True,
    )
    print(
        f"RAM tcn_state {ram['tcn_state']} iqr_state {ram['iqr_state']} "
        f"tcn_only_static_ram {ram['tcn_only_static_ram']} "
        f"combined_static_ram {ram['combined_static_ram']}",
        flush=True,
    )
    print(f"LOAD_FLAGS {' '.join(flags)}", flush=True)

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
    log_path = derived / "stage4_affiliation.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("scoring Global STD5 gate", flush=True)
    means, stds = fit_means_stds(train["values"], train["labels"])
    std_alarms = predict(test["values"], means, stds, tol=5.0)
    test_table = build_blocks(labels, test["index"], channels, [(0, len(test["index"]))])[0]
    rows = []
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
    rows.extend(gate_rows)
    gate_combined = float(gate_rows[0].f05)
    gate_ok = gate_combined == GATE_COMBINED
    print(f"GATE Global STD5 combined {gate_combined!r} expected {GATE_COMBINED!r} ok {gate_ok}", flush=True)

    graph8, header_thr8 = graph_from_header(HEADER_DIR / "tcn_int8.h", pack4=False)
    graph4, header_thr4 = graph_from_header(HEADER_DIR / "tcn_int4.h", pack4=True)
    joined = np.vstack([train["values"], test["values"]])
    n_train = len(train["values"])
    n_test = len(test["values"])
    scaled = (joined - graph8.norm_mean) / graph8.norm_std

    print("python integer.py int8 forward", flush=True)
    py_heads = integer_forward_sequence(graph8, scaled)

    print("QEMU int8 bulk forward", flush=True)
    qemu_heads, cycles, instret = _qemu_heads(joined, graph8, pack4=False, port=34601)
    head_mismatch = int(np.sum(qemu_heads != py_heads))
    print(f"HEAD_MISMATCH {head_mismatch} of {qemu_heads.size}", flush=True)

    slice_mismatch = 0
    slice_count = 0
    for name, start, end in _slice_bounds(n_train, n_test):
        piece = joined[start:end]
        q_heads, _, _ = _qemu_heads(piece, graph8, pack4=False, port=34602)
        py_slice = integer_forward_sequence(graph8, (piece - graph8.norm_mean) / graph8.norm_std)
        bad = int(np.sum(q_heads != py_slice))
        slice_mismatch += bad
        slice_count += int(q_heads.size)
        print(f"slice {name} rows {end - start} head_mismatch {bad}", flush=True)
    print(f"SLICE_HEAD_MISMATCH {slice_mismatch} of {slice_count}", flush=True)

    py_errors, py_valid = _errors_from_heads(graph8, joined, py_heads)
    qemu_errors, qemu_valid = _errors_from_heads(graph8, joined, qemu_heads)
    fit_nominal = np.zeros(len(joined), dtype=bool)
    fit_nominal[:n_train] = np.all(train["labels"] == 0, axis=1)
    mask = fit_nominal & py_valid
    levels = np.quantile(py_errors[mask], QUANTILE, axis=0)
    print(f"int8 thresholds {levels.tolist()} header {header_thr8.tolist()}", flush=True)
    py_alarms = _alarms(py_errors, py_valid, n_train, train["labels"], levels)
    qemu_alarms = _alarms(qemu_errors, qemu_valid, n_train, train["labels"], levels)
    alarm_mismatch = int(np.sum(qemu_alarms != py_alarms))
    print(f"ALARM_MISMATCH {alarm_mismatch} of {qemu_alarms.size}", flush=True)
    write_scores(derived / "mission1_lightweight_stage4_int8_qemu_scores.csv", qemu_alarms)

    scored = rows_for_alarms(
        "tcn_int8_qemu",
        "test",
        test_table.table,
        test["index"],
        qemu_alarms,
        7078,
        "0",
        "QEMU RV32IM int8 TCN, static allocation, Stage 3 integer graph",
        log_path,
        True,
        True,
    )
    rows.extend(scored)
    print(
        f"tcn_int8_qemu combined {scored[0].f05} anomalies {scored[1].f05} "
        f"rare {scored[0].rare_hits}/{scored[0].rare_total}",
        flush=True,
    )

    print("QEMU int4 slice parity", flush=True)
    scaled4 = (joined - graph4.norm_mean) / graph4.norm_std
    int4_mismatch = 0
    int4_count = 0
    for name, start, end in _slice_bounds(n_train, n_test):
        piece = joined[start:end]
        q_heads, _, _ = _qemu_heads(piece, graph4, pack4=True, port=34603)
        py_slice = integer_forward_sequence(graph4, scaled4[start:end])
        bad = int(np.sum(q_heads != py_slice))
        int4_mismatch += bad
        int4_count += int(q_heads.size)
        print(f"int4 slice {name} head_mismatch {bad}", flush=True)
    print(f"INT4_HEAD_MISMATCH {int4_mismatch} of {int4_count}", flush=True)
    print(f"int4 header thresholds {header_thr4.tolist()}", flush=True)

    renode_mismatch = 0
    renode_count = 0
    if find_renode() is None:
        print("RENODE skipped: binary or virt platform not found", flush=True)
    else:
        print("Renode virt int8 slice parity", flush=True)
        for name, start, end in _slice_bounds(n_train, n_test):
            piece = joined[start:end]
            r_heads, _, _ = _renode_heads(piece, graph8, pack4=False, port=34604)
            py_slice = integer_forward_sequence(graph8, (piece - graph8.norm_mean) / graph8.norm_std)
            bad = int(np.sum(r_heads != py_slice))
            renode_mismatch += bad
            renode_count += int(r_heads.size)
            print(f"renode slice {name} rows {end - start} head_mismatch {bad}", flush=True)
        print(f"RENODE_HEAD_MISMATCH {renode_mismatch} of {renode_count}", flush=True)

    n = int(joined.shape[0])
    cycles_per = cycles / n
    instret_per = instret / n
    print(f"cycles_total {cycles} instret_total {instret}", flush=True)
    print(f"cycles_per_sample {cycles_per} instret_per_sample {instret_per}", flush=True)
    for clock in CLOCKS_HZ:
        latency = cycles_per / float(clock)
        margin = CADENCE_S / latency if latency > 0 else float("inf")
        print(
            f"projected_clock_hz {clock} latency_s {latency} cadence_s {CADENCE_S} margin {margin}",
            flush=True,
        )

    table = render_table(rows)
    table_path = args.output_dir / "stage4_results.csv"
    table_path.write_text(table + "\n")
    print(table, flush=True)
    print(f"wrote {table_path}", flush=True)
    print(f"GATE_OK {gate_ok}", flush=True)
    print(f"HEAD_PARITY_OK {head_mismatch == 0 and slice_mismatch == 0 and int4_mismatch == 0}", flush=True)
    print(f"ALARM_PARITY_OK {alarm_mismatch == 0}", flush=True)
    renode_ok = find_renode() is None or (renode_count > 0 and renode_mismatch == 0)
    print(f"RENODE_PARITY_OK {renode_ok}", flush=True)
    ok = (
        gate_ok
        and head_mismatch == 0
        and slice_mismatch == 0
        and alarm_mismatch == 0
        and int4_mismatch == 0
        and renode_ok
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
