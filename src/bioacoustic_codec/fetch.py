"""Downloading model files with an integrity check.

Weights are fetched at run time and never committed. Each one is checked against a
SHA-256 written in the code, so that a changed or corrupted file stops the run instead
of silently changing the results.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def download_verified(url: str, path: Path, sha256: str) -> Path:
    """Download ``url`` to ``path`` unless a file with the expected SHA-256 is already there.

    The file is written next to ``path`` and moved into place only once its hash matches;
    a mismatch removes it and raises ``ValueError``. Only HTTPS URLs are accepted.
    """
    if not url.startswith("https://"):
        raise ValueError(f"refusing to download over a non-HTTPS URL: {url}")
    if path.exists() and sha256_file(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:  # noqa: S310 (scheme checked above)
        for block in iter(lambda: response.read(CHUNK), b""):
            out.write(block)
    found = sha256_file(partial)
    if found != sha256:
        partial.unlink()
        raise ValueError(f"checksum mismatch for {url}: expected {sha256}, got {found}")
    os.replace(partial, path)
    return path
