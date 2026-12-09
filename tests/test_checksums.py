import hashlib
from pathlib import Path

import pytest

from pipeline.checksums import md5_file, verify_md5


def test_md5_matches_hashlib(tmp_path: Path):
    target = tmp_path / "blob.bin"
    payload = b"esa-adb-v2"
    target.write_bytes(payload)
    assert md5_file(target) == hashlib.md5(payload).hexdigest()


def test_verify_md5_rejects_a_different_digest(tmp_path: Path):
    target = tmp_path / "blob.bin"
    target.write_bytes(b"payload")
    with pytest.raises(ValueError, match="md5"):
        verify_md5(target, "0" * 32, expected_bytes=len(b"payload"))


def test_verify_md5_rejects_a_different_size(tmp_path: Path):
    target = tmp_path / "blob.bin"
    target.write_bytes(b"payload")
    digest = hashlib.md5(b"payload").hexdigest()
    with pytest.raises(ValueError, match="bytes"):
        verify_md5(target, digest, expected_bytes=3)
