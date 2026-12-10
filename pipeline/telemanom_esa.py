"""Fetch the published Telemanom-ESA weights without a Kaggle login.

The archive is the public model
``kotrix/telemanom-esa-baseline-channels41-46``, TensorFlow2 variation
``default``, version 1. The Kaggle API redirects an anonymous GET to
object storage. This module does not send credentials, does not record
the redirected address, and checks the archive against a hash taken
from the copy that was scored.

The reconstruction file inside the archive has 521280 rows. That is the
competition fragment, not the 7364161-row benchmark test, so it is not
scored. Inference uses ``model.h5`` on this repository's series.
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from models.telemanom import CHANNELS, WINDOW, TelemanomESA, load_keras_weights, prediction_errors


DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/models/kotrix/"
    "telemanom-esa-baseline-channels41-46/TensorFlow2/default/1/download"
)
SOURCE = "kotrix/telemanom-esa-baseline-channels41-46 TensorFlow2/default/1"
LICENSE = "CC BY 3.0 IGO"
ARCHIVE_SHA256 = "e1288ab578be8abaa63654e6abe79a9df291ee16ba21e2c9eb772752e1a874d7"
H5_SHA256 = "6c4534dcb55d93b5a1f5673e43335d838d2a2bd8d469c65fce9dfb897d825346"
_BUNDLE = (
    "Telemanom-ESA-baseline-channels41-46/Telemanom-ESA/"
    "1b686e08c798457aa30dcfb02bd86868/ESA-Mission1/kaggle_test/1"
)
H5_MEMBER = f"{_BUNDLE}/model.h5"
MEANS_MEMBER = f"{_BUNDLE}/model.h5.means"
STDS_MEMBER = f"{_BUNDLE}/model.h5.stds"
RECONSTRUCTION_ROWS = 521280


class TelemanomUnavailable(Exception):
    """The weights could not be fetched or did not match the recorded hash."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_archive(path: Path) -> str:
    """Return the archive hash, downloading only when the local file differs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and _sha256(path) == ARCHIVE_SHA256:
        return ARCHIVE_SHA256
    temporary = path.with_suffix(path.suffix + ".partial")
    request = urllib.request.Request(DOWNLOAD_URL, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            status = getattr(response, "status", 200)
            with temporary.open("wb") as handle:
                for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                    handle.write(chunk)
    except urllib.error.HTTPError as exc:
        temporary.unlink(missing_ok=True)
        raise TelemanomUnavailable(
            f"anonymous GET of the public model API returned HTTP {exc.code}. No login was sent."
        ) from exc
    except urllib.error.URLError as exc:
        temporary.unlink(missing_ok=True)
        raise TelemanomUnavailable(f"anonymous download failed: {exc.reason}. No login was sent.") from exc
    if status != 200:
        temporary.unlink(missing_ok=True)
        raise TelemanomUnavailable(f"anonymous GET returned HTTP {status}. No login was sent.")
    digest = _sha256(temporary)
    if digest != ARCHIVE_SHA256:
        temporary.unlink(missing_ok=True)
        raise TelemanomUnavailable(
            f"downloaded archive sha256 {digest} does not match the recorded {ARCHIVE_SHA256}"
        )
    temporary.replace(path)
    return digest


def _read_scale(archive: tarfile.TarFile, member: str) -> np.ndarray:
    extracted = archive.extractfile(member)
    if extracted is None:
        raise TelemanomUnavailable(f"archive has no {member.split('/')[-1]}")
    values = np.array([float(line) for line in extracted.read().decode().split() if line.strip()])
    if values.shape != (CHANNELS,):
        raise TelemanomUnavailable(f"{member.split('/')[-1]} has shape {values.shape}")
    return values.astype(np.float64)


def extract_weights(archive_path: Path, directory: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    """Write ``model.h5`` and return it with the published mean and std."""
    directory.mkdir(parents=True, exist_ok=True)
    h5_path = directory / "model.h5"
    with tarfile.open(archive_path) as archive:
        means = _read_scale(archive, MEANS_MEMBER)
        stds = _read_scale(archive, STDS_MEMBER)
        extracted = archive.extractfile(H5_MEMBER)
        if extracted is None:
            raise TelemanomUnavailable("archive has no model.h5")
        h5_path.write_bytes(extracted.read())
    digest = _sha256(h5_path)
    if digest != H5_SHA256:
        h5_path.unlink(missing_ok=True)
        raise TelemanomUnavailable(f"model.h5 sha256 {digest} does not match the recorded {H5_SHA256}")
    np.savez(directory / "scale.npz", means=means, stds=stds)
    return h5_path, means, stds


def load_published(archive_path: Path, directory: Path) -> tuple[TelemanomESA, np.ndarray, np.ndarray, str]:
    digest = ensure_archive(archive_path)
    scale_path = directory / "scale.npz"
    h5_path = directory / "model.h5"
    if h5_path.exists() and scale_path.exists() and _sha256(h5_path) == H5_SHA256:
        with np.load(scale_path) as stored:
            means = stored["means"]
            stds = stored["stds"]
    else:
        h5_path, means, stds = extract_weights(archive_path, directory)
    model = TelemanomESA()
    load_keras_weights(model, h5_path)
    return model, means, stds, digest


def cached_errors(
    cache_path: Path,
    model: TelemanomESA,
    means: np.ndarray,
    stds: np.ndarray,
    series: np.ndarray,
    origin: int,
    history: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Errors from ``origin - history`` onward, computed once and reused.

    ``origin`` is the first scored row. The history covers the longest
    trailing threshold window plus the model window.
    """
    start = max(0, origin - history - WINDOW)
    scored_from = origin - start
    key = f"{start}:{len(series)}"
    if cache_path.exists():
        with np.load(cache_path) as stored:
            if str(stored["key"].item()) == key:
                return stored["errors"].copy(), stored["valid"].copy(), int(stored["scored_from"])
    errors, valid = prediction_errors(model, series[start:], means, stds, window=WINDOW)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, errors=errors, valid=valid, scored_from=np.int64(scored_from), key=np.array(key))
    return errors, valid, scored_from
