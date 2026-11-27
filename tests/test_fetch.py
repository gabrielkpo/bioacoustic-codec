from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from bioacoustic_codec import fetch

PAYLOAD = b"weights" * 1000
GOOD = hashlib.sha256(PAYLOAD).hexdigest()


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    calls: list[str] = []

    def urlopen(url: str, timeout: float) -> _Response:
        calls.append(url)
        return _Response(payload)

    monkeypatch.setattr("bioacoustic_codec.fetch.urllib.request.urlopen", urlopen)
    return calls


def test_download_checks_and_reuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _serve(monkeypatch, PAYLOAD)
    target = tmp_path / "models" / "w.pt"
    assert fetch.download_verified("https://example.org/w.pt", target, GOOD) == target
    assert target.read_bytes() == PAYLOAD
    fetch.download_verified("https://example.org/w.pt", target, GOOD)
    assert len(calls) == 1  # a matching file on disk is not fetched again
    assert fetch.sha256_file(target) == GOOD


def test_mismatch_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, b"tampered")
    target = tmp_path / "w.pt"
    with pytest.raises(ValueError, match="checksum mismatch"):
        fetch.download_verified("https://example.org/w.pt", target, GOOD)
    assert not target.exists() and not (tmp_path / "w.pt.part").exists()


def test_stale_file_is_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _serve(monkeypatch, PAYLOAD)
    target = tmp_path / "w.pt"
    target.write_bytes(b"old")
    fetch.download_verified("https://example.org/w.pt", target, GOOD)
    assert calls and target.read_bytes() == PAYLOAD


def test_only_https(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-HTTPS"):
        fetch.download_verified("http://example.org/w.pt", tmp_path / "w.pt", GOOD)
