"""Read objects of the public NOAA bucket over HTTP range requests."""

from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

BUCKET = "noaa-passive-bioacoustic"
CORPUS_PREFIX = "dclde/2027/dclde_2027_killer_whales/"
OBJECT_URL = f"https://storage.googleapis.com/{BUCKET}/"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
TIMEOUT_S = 60

Fetch = Callable[[str, int, int], bytes]


def _check_url(url: str) -> None:
    if not url.startswith(OBJECT_URL) and not url.startswith(LIST_URL):
        raise ValueError(f"refusing to fetch a URL outside the corpus bucket: {url}")


def http_range(url: str, start: int, end: int) -> bytes:
    """Return bytes [start, end] (inclusive) of a bucket object."""
    _check_url(url)
    # S310: the URL was checked against the bucket prefix just above
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:  # noqa: S310
        status = getattr(resp, "status", 206)
        data: bytes = resp.read()
    if status != 206:  # a server that ignores Range would return the whole object
        raise OSError(f"expected a partial response (206), got {status} for {url}")
    if len(data) != end - start + 1:
        raise OSError(f"expected {end - start + 1} bytes, got {len(data)} for {url}")
    return data


def object_url(name: str) -> str:
    """Public URL of an object, from its full name in the bucket."""
    return OBJECT_URL + urllib.parse.quote(name)


def list_objects(prefix: str = CORPUS_PREFIX) -> Iterator[dict[str, Any]]:
    """Yield {"name", "size"} for every object under ``prefix``."""
    token: str | None = None
    while True:
        query: dict[str, str | int] = {
            "prefix": prefix,
            "fields": "nextPageToken,items(name,size)",
            "maxResults": 1000,
        }
        if token:
            query["pageToken"] = token
        url = LIST_URL + "?" + urllib.parse.urlencode(query)
        _check_url(url)
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:  # noqa: S310 (bucket URL)
            page = json.load(resp)
        for item in page.get("items", []):
            yield {"name": item["name"], "size": int(item["size"])}
        token = page.get("nextPageToken")
        if not token:
            return


class RangeFile(io.RawIOBase):
    """Seekable, read-only file over HTTP range requests, with a block cache."""

    def __init__(
        self, url: str, size: int, block_size: int = 1 << 18, fetch: Fetch = http_range
    ) -> None:
        super().__init__()
        self.url = url
        self.size = size
        self.block_size = block_size
        self.fetch = fetch
        self.bytes_fetched = 0
        self._pos = 0
        self._cache: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self.size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if pos < 0:
            raise ValueError("negative seek position")
        self._pos = pos
        return pos

    def _block(self, index: int) -> bytes:
        if index not in self._cache:
            start = index * self.block_size
            end = min(start + self.block_size, self.size) - 1
            data = self.fetch(self.url, start, end)
            self.bytes_fetched += len(data)
            self._cache[index] = data
        return self._cache[index]

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        n = min(len(view), self.size - self._pos)
        if n <= 0:
            return 0
        done = 0
        while done < n:
            index, offset = divmod(self._pos + done, self.block_size)
            chunk = self._block(index)[offset : offset + n - done]
            if not chunk:
                break
            view[done : done + len(chunk)] = chunk
            done += len(chunk)
        self._pos += done
        return done
