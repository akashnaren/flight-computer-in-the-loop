"""Talk to the Stage 4 firmware over a host pipe or an emulator serial socket."""

from __future__ import annotations

import shutil
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


CMD_PING = 1
CMD_LOAD_INT8 = 2
CMD_LOAD_INT4 = 3
CMD_RESET = 4
CMD_SET_F64 = 5
CMD_STEP = 6
CMD_BATCH = 7
CMD_IQR_RESET = 8
CMD_IQR_STEP = 9
CMD_IQR_BATCH = 10
CMD_HALT = 11
CMD_REQUANT = 12
CMD_BULK_RAM = 13


class FirmwareLink:
    def __init__(self, reader, writer, closer) -> None:
        self._reader = reader
        self._writer = writer
        self._closer = closer

    def close(self) -> None:
        try:
            self.halt()
        except Exception:
            pass
        self._closer()

    def _write(self, data: bytes) -> None:
        self._writer(data)

    def _read(self, n: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < n:
            piece = self._reader(n - len(chunks))
            if not piece:
                raise RuntimeError("firmware closed the link")
            chunks.extend(piece)
        return bytes(chunks)

    def ping(self) -> None:
        self._write(bytes([CMD_PING]))
        pong = self._read(4)
        if pong != b"PONG":
            raise RuntimeError(f"unexpected ping reply {pong!r}")

    def load(self, pack4: bool) -> None:
        self._write(bytes([CMD_LOAD_INT4 if pack4 else CMD_LOAD_INT8]))

    def reset(self) -> None:
        self._write(bytes([CMD_RESET]))

    def set_f64(self, payload: bytes) -> None:
        if len(payload) != 14 * 8:
            raise ValueError(f"f64 payload is {len(payload)} bytes, expected {14 * 8}")
        self._write(bytes([CMD_SET_F64]) + payload)

    def step(self, sample: np.ndarray) -> tuple[np.ndarray, int, int]:
        values = np.asarray(sample, dtype=np.float64).reshape(6)
        self._write(bytes([CMD_STEP]) + values.tobytes())
        head = np.frombuffer(self._read(6), dtype=np.int8).copy()
        cycles = struct.unpack("<Q", self._read(8))[0]
        instret = struct.unpack("<Q", self._read(8))[0]
        return head, int(cycles), int(instret)

    def batch(self, samples: np.ndarray) -> tuple[np.ndarray, int, int]:
        values = np.ascontiguousarray(samples, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 6:
            raise ValueError(f"samples shape {values.shape}, expected (n, 6)")
        n = int(values.shape[0])
        heads = np.empty((n, 6), dtype=np.int8)
        cycles = 0
        instret = 0
        chunk = 256
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            piece = values[start:stop]
            count = int(piece.shape[0])
            self._write(bytes([CMD_BATCH]) + struct.pack("<I", count) + piece.tobytes())
            heads[start:stop] = np.frombuffer(self._read(count * 6), dtype=np.int8).reshape(count, 6)
            cycles += struct.unpack("<Q", self._read(8))[0]
            instret += struct.unpack("<Q", self._read(8))[0]
        return heads, int(cycles), int(instret)

    def iqr_reset(self) -> None:
        self._write(bytes([CMD_IQR_RESET]))

    def iqr_batch(self, samples: np.ndarray) -> np.ndarray:
        values = np.ascontiguousarray(samples, dtype=np.float64)
        n = int(values.shape[0])
        alarms = np.empty((n, 6), dtype=np.uint8)
        chunk = 256
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            piece = values[start:stop]
            count = int(piece.shape[0])
            self._write(bytes([CMD_IQR_BATCH]) + struct.pack("<I", count) + piece.tobytes())
            alarms[start:stop] = np.frombuffer(self._read(count * 6), dtype=np.uint8).reshape(count, 6)
        return alarms

    def requant(self, value: int, multiplier: int, shift: int) -> int:
        payload = struct.pack("<iii", int(value), int(multiplier), int(shift))
        self._write(bytes([CMD_REQUANT]) + payload)
        return struct.unpack("<i", self._read(4))[0]

    def bulk_ram(self, n: int) -> tuple[np.ndarray, int, int]:
        self._write(bytes([CMD_BULK_RAM]))
        heads = np.frombuffer(self._read(n * 6), dtype=np.int8).reshape(n, 6).copy()
        cycles = struct.unpack("<Q", self._read(8))[0]
        instret = struct.unpack("<Q", self._read(8))[0]
        return heads, int(cycles), int(instret)

    def halt(self) -> None:
        self._write(bytes([CMD_HALT]))


def open_host(binary: Path) -> FirmwareLink:
    proc = subprocess.Popen(
        [str(binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("host firmware pipes were not created")

    def reader(n: int) -> bytes:
        return proc.stdout.read(n)

    def writer(data: bytes) -> None:
        proc.stdin.write(data)
        proc.stdin.flush()

    def closer() -> None:
        proc.kill()
        proc.wait(timeout=5)

    return FirmwareLink(reader, writer, closer)


def write_bulk_blob(path: Path, samples: np.ndarray) -> None:
    values = np.ascontiguousarray(samples, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<I", int(values.shape[0])))
        handle.write(values.tobytes())


def open_qemu(elf: Path, port: int, bulk_blob: Path | None = None, ram_mb: int = 128) -> tuple[FirmwareLink, subprocess.Popen]:
    command = [
        "qemu-system-riscv32",
        "-machine",
        "virt",
        "-cpu",
        "rv32",
        "-m",
        f"{ram_mb}M",
        "-nographic",
        "-bios",
        "none",
        "-kernel",
        str(elf),
        "-serial",
        f"tcp:127.0.0.1:{port},server=on,wait=on",
        "-monitor",
        "none",
    ]
    if bulk_blob is not None:
        command.extend(["-device", f"loader,file={bulk_blob},addr=0x82000000,force-raw=on"])
    qemu = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    sock = None
    deadline = time.time() + 10
    last_error = None
    while time.time() < deadline:
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=1)
            break
        except OSError as exc:
            last_error = exc
            if qemu.poll() is not None:
                err = qemu.stderr.read().decode("utf-8", "replace") if qemu.stderr else ""
                raise RuntimeError(f"QEMU exited before the serial socket opened: {err}") from exc
            time.sleep(0.05)
    if sock is None:
        qemu.kill()
        raise RuntimeError(f"could not connect to QEMU serial on port {port}: {last_error}")
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def reader(n: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < n:
            piece = sock.recv(n - len(chunks))
            if not piece:
                break
            chunks.extend(piece)
        return bytes(chunks)

    def writer(data: bytes) -> None:
        sock.sendall(data)

    def closer() -> None:
        sock.close()
        qemu.kill()
        qemu.wait(timeout=5)

    return FirmwareLink(reader, writer, closer), qemu


def find_renode() -> Path | None:
    candidates = []
    found = shutil.which("renode")
    if found:
        candidates.append(Path(found))
    candidates.append(Path("/tmp/renode/renode"))
    for binary in candidates:
        repl = binary.parent / "platforms" / "cpus" / "riscv_virt.repl"
        if binary.is_file() and repl.is_file():
            return binary
    return None


def open_renode(elf: Path, port: int, bulk_blob: Path) -> tuple[FirmwareLink, subprocess.Popen]:
    binary = find_renode()
    if binary is None:
        raise RuntimeError("renode is not available")
    repl = binary.parent / "platforms" / "cpus" / "riscv_virt.repl"
    if not repl.is_file():
        raise RuntimeError(f"Renode virt platform is missing: {repl}")
    script = Path(tempfile.mkdtemp(prefix="stage4_renode_")) / "run.resc"
    script.write_text(
        "\n".join(
            [
                'mach create "stage4"',
                f"machine LoadPlatformDescription @{repl}",
                f"sysbus LoadELF @{elf}",
                f"sysbus LoadBinary @{bulk_blob} 0x82000000",
                "cpu PC 0x80000000",
                f'emulation CreateServerSocketTerminal {port} "uart" false',
                "connector Connect uart0 uart",
                "start",
                "",
            ]
        )
    )
    renode = subprocess.Popen(
        [str(binary), "--disable-xwt", "--plain", str(script)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    sock = None
    deadline = time.time() + 20
    last_error = None
    while time.time() < deadline:
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=1)
            break
        except OSError as exc:
            last_error = exc
            if renode.poll() is not None:
                err = renode.stderr.read().decode("utf-8", "replace") if renode.stderr else ""
                raise RuntimeError(f"Renode exited before the serial socket opened: {err}") from exc
            time.sleep(0.05)
    if sock is None:
        renode.kill()
        raise RuntimeError(f"could not connect to Renode serial on port {port}: {last_error}")
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def reader(n: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < n:
            piece = sock.recv(n - len(chunks))
            if not piece:
                break
            chunks.extend(piece)
        return bytes(chunks)

    def writer(data: bytes) -> None:
        sock.sendall(data)

    def closer() -> None:
        sock.close()
        renode.kill()
        renode.wait(timeout=5)

    return FirmwareLink(reader, writer, closer), renode
