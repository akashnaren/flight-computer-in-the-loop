"""Download and check the ESA Anomaly Dataset v2 Mission 1 archive.

The Zenodo record 15237121 lists one checksum for the Mission 1 zip. Inner
files have no checksums on that record.
"""

import urllib.request
from pathlib import Path

from pipeline.checksums import verify_md5
from pipeline.mission import (
    MISSION1_ZIP_BYTES,
    MISSION1_ZIP_MD5,
    MISSION1_ZIP_NAME,
    MISSION1_ZIP_URL,
)


def download_mission1_zip(dest: Path, url: str = MISSION1_ZIP_URL) -> Path:
    """Download the archive, resuming a partial file when the server allows it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    if existing == MISSION1_ZIP_BYTES:
        return dest
    headers = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        status = getattr(response, "status", 200)
        mode = "ab" if status == 206 and existing > 0 else "wb"
        if mode == "wb":
            existing = 0
        total = response.headers.get("Content-Length")
        remaining = int(total) if total is not None else None
        written = existing
        with dest.open(mode) as handle:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                handle.write(block)
                written += len(block)
                if remaining:
                    done = written - existing
                    print(f"downloaded {written} bytes ({done}/{remaining} this request)", flush=True)
    return dest


def verify_mission1_zip(path: Path) -> str:
    print(f"checking {path} ({path.stat().st_size} bytes) against Zenodo md5", flush=True)
    digest = verify_md5(path, MISSION1_ZIP_MD5, MISSION1_ZIP_BYTES)
    print(f"md5 {digest} matches {MISSION1_ZIP_NAME}", flush=True)
    return digest


def default_zip_path(data_dir: Path) -> Path:
    return data_dir / MISSION1_ZIP_NAME
