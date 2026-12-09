"""Checksums for the Zenodo v2 Mission 1 archive."""

import hashlib
from pathlib import Path


def md5_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_md5(path: Path, expected_md5: str, expected_bytes: int | None = None) -> str:
    """Return the hex digest. Raise ValueError when the size or digest differs."""
    size = path.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        raise ValueError(f"{path} is {size} bytes, expected {expected_bytes}")
    actual = md5_file(path)
    if actual != expected_md5:
        raise ValueError(f"{path} md5 is {actual}, expected {expected_md5}")
    return actual
