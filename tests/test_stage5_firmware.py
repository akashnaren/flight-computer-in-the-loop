import subprocess
from pathlib import Path

from pipeline.stage4 import firmware_ram, load_segment_flags


ROOT = Path(__file__).resolve().parents[1]
ELF = ROOT / "emulator" / "out" / "stage4_rv32.elf"


def _build():
    subprocess.run(["make", "-C", str(ROOT / "emulator"), "riscv"], check=True)


def test_linker_phdrs_split_rx_and_rw_loads():
    _build()
    flags = load_segment_flags(ELF)
    assert flags == ["R E", "RW"]
    assert all(not ("W" in flag and "E" in flag) for flag in flags)


def test_tcn_only_ram_is_smaller_than_combined_iqr_image():
    _build()
    ram = firmware_ram(ELF)
    assert ram["tcn_state"] > 0
    assert ram["iqr_state"] > ram["tcn_state"]
    assert ram["tcn_only_static_ram"] == ram["combined_static_ram"] - ram["iqr_state"]
    assert ram["tcn_only_static_ram"] < ram["combined_static_ram"]
    assert ram["combined_static_ram"] == ram["data"] + ram["bss"]
