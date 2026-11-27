from __future__ import annotations

import io
import json
from typing import Any

import pytest

from bioacoustic_codec.data import remote
from bioacoustic_codec.data.remote import RangeFile, http_range, list_objects, object_url
from tests.conftest import FakeBucket


def test_range_file_reads_seeks_and_caches() -> None:
    blob = bytes(range(256)) * 10
    bucket = FakeBucket(blob)
    f = RangeFile("u", len(blob), block_size=100, fetch=bucket.fetch)
    assert f.readable() and f.seekable()
    assert f.read(5) == blob[:5]
    f.seek(250)
    assert f.read(100) == blob[250:350]
    assert f.tell() == 350
    f.seek(-10, io.SEEK_END)
    assert f.read() == blob[-10:]
    f.seek(-5, io.SEEK_CUR)
    assert f.read(5) == blob[-5:]
    assert f.read(1) == b""
    calls = bucket.calls
    f.seek(0)
    f.read(5)
    assert bucket.calls == calls  # cached block
    assert f.bytes_fetched <= len(blob)


def test_range_file_rejects_bad_seek() -> None:
    f = RangeFile("u", 10, fetch=FakeBucket(b"0123456789").fetch)
    with pytest.raises(ValueError):
        f.seek(-1)
    with pytest.raises(ValueError):
        f.seek(0, 7)


def test_object_url_quotes_name() -> None:
    assert object_url("a b/c.wav").endswith("a%20b/c.wav")
    assert object_url("x").startswith(remote.OBJECT_URL)


def test_fetch_refuses_foreign_host() -> None:
    with pytest.raises(ValueError):
        http_range("https://example.com/file", 0, 1)


class _Resp(io.BytesIO):
    status = 206

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_http_range_sends_range_header(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_open(req: Any, timeout: int) -> _Resp:
        seen["range"] = req.get_header("Range")
        return _Resp(b"abc")

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    assert http_range(object_url("x"), 2, 4) == b"abc"
    assert seen["range"] == "bytes=2-4"


def test_http_range_rejects_full_or_short_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    whole = _Resp(b"abcdefgh")
    whole.status = 200  # a server ignoring the Range header

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: whole)
    with pytest.raises(OSError, match="206"):
        http_range(object_url("x"), 2, 4)
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout: _Resp(b"ab"))
    with pytest.raises(OSError, match="expected 3 bytes"):
        http_range(object_url("x"), 2, 4)


def test_list_objects_follows_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = [
        {"items": [{"name": "a", "size": "1"}], "nextPageToken": "t"},
        {"items": [{"name": "b", "size": "2"}]},
    ]

    def fake_open(url: str, timeout: int) -> _Resp:
        page = pages[1] if "pageToken=t" in url else pages[0]
        return _Resp(json.dumps(page).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_open)
    assert list(list_objects()) == [{"name": "a", "size": 1}, {"name": "b", "size": 2}]
