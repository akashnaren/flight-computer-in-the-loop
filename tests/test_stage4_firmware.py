import subprocess
from pathlib import Path

import numpy as np

from models.iqr import IQRSpec, alarms_from_rolling
from pipeline.stage4_headers import f64_payload, graph_from_header
from pipeline.stage4_link import open_host, open_qemu, write_bulk_blob
from quantization.integer import integer_forward_sequence
from quantization.params import multiply_by_quantized_multiplier


ROOT = Path(__file__).resolve().parents[1]


def _build():
    subprocess.run(["make", "-C", str(ROOT / "emulator"), "host", "riscv"], check=True)


def test_host_requant_matches_python():
    _build()
    link = open_host(ROOT / "emulator" / "out" / "stage4_host")
    try:
        link.ping()
        cases = [(0, 1424010367, -9), (123456, 1424010367, -9), (-99999, 1074462293, -8), (50, 1618784392, -2)]
        for value, multiplier, shift in cases:
            got = link.requant(value, multiplier, shift)
            expect = int(multiply_by_quantized_multiplier(np.array([value], dtype=np.int32), multiplier, shift)[0])
            assert got == expect
    finally:
        link.close()


def test_host_int8_heads_match_integer_py():
    _build()
    graph, _thresholds = graph_from_header(ROOT / "quantization" / "headers" / "tcn_int8.h", pack4=False)
    rng = np.random.default_rng(0)
    values = rng.normal(loc=graph.norm_mean, scale=graph.norm_std, size=(320, 6))
    expected = integer_forward_sequence(graph, (values - graph.norm_mean) / graph.norm_std)
    link = open_host(ROOT / "emulator" / "out" / "stage4_host")
    try:
        link.ping()
        link.load(False)
        link.set_f64(f64_payload(graph))
        link.reset()
        heads, _cycles, _instret = link.batch(values)
    finally:
        link.close()
    assert np.array_equal(heads, expected)


def test_firmware_stack_stays_below_bulk_window():
    _build()
    symbols = subprocess.check_output(
        ["riscv64-unknown-elf-nm", str(ROOT / "emulator" / "out" / "stage4_rv32.elf")],
        text=True,
    )
    stack_top = None
    for line in symbols.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == "_stack_top":
            stack_top = int(parts[0], 16)
    assert stack_top is not None
    assert stack_top <= 0x82000000


def test_qemu_int8_heads_match_integer_py():
    _build()
    graph, _thresholds = graph_from_header(ROOT / "quantization" / "headers" / "tcn_int8.h", pack4=False)
    rng = np.random.default_rng(1)
    values = rng.normal(loc=graph.norm_mean, scale=graph.norm_std, size=(256, 6))
    expected = integer_forward_sequence(graph, (values - graph.norm_mean) / graph.norm_std)
    blob = Path("/tmp/stage4_test_bulk.bin")
    write_bulk_blob(blob, values)
    link, _qemu = open_qemu(ROOT / "emulator" / "out" / "stage4_rv32.elf", 34701, bulk_blob=blob, ram_mb=256)
    try:
        link.ping()
        link.load(False)
        link.set_f64(f64_payload(graph))
        link.reset()
        heads, cycles, instret = link.bulk_ram(len(values))
    finally:
        link.close()
    assert np.array_equal(heads, expected)
    assert cycles > 0
    assert instret > 0


def test_qemu_int4_heads_match_integer_py():
    _build()
    graph, _thresholds = graph_from_header(ROOT / "quantization" / "headers" / "tcn_int4.h", pack4=True)
    rng = np.random.default_rng(2)
    values = rng.normal(loc=graph.norm_mean, scale=graph.norm_std, size=(192, 6))
    expected = integer_forward_sequence(graph, (values - graph.norm_mean) / graph.norm_std)
    blob = Path("/tmp/stage4_test_int4.bin")
    write_bulk_blob(blob, values)
    link, _qemu = open_qemu(ROOT / "emulator" / "out" / "stage4_rv32.elf", 34702, bulk_blob=blob, ram_mb=256)
    try:
        link.ping()
        link.load(True)
        link.set_f64(f64_payload(graph))
        link.reset()
        heads, _cycles, _instret = link.bulk_ram(len(values))
    finally:
        link.close()
    assert np.array_equal(heads, expected)


def test_host_iqr_matches_python_trailing_rule():
    _build()
    rng = np.random.default_rng(3)
    values = rng.normal(size=(20200, 6))
    values[20170] += 8.0
    spec = IQRSpec(scope="sum", alpha=6.0, beta=6.0, window=20160, post_k=1, post_extend=2)
    expected = alarms_from_rolling(values, spec)
    link = open_host(ROOT / "emulator" / "out" / "stage4_host")
    try:
        link.ping()
        link.iqr_reset()
        got = link.iqr_batch(values)
    finally:
        link.close()
    assert np.array_equal(got, expected)
    assert int(expected.sum()) > 0
