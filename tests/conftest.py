from __future__ import annotations

import io
import struct

import numpy as np
import numpy.typing as npt
import pytest


def make_wav(
    samples: npt.NDArray[np.int64],
    rate: int,
    bits: int,
    channels: int = 1,
    extensible: bool = False,
    data_size_override: int | None = None,
    extra_chunk: bool = False,
) -> bytes:
    width = bits // 8
    interleaved = np.repeat(samples, channels)
    if width == 3:
        u = (interleaved.astype(np.int64) & 0xFFFFFF).astype(np.uint32)
        raw = np.stack([u & 0xFF, (u >> 8) & 0xFF, (u >> 16) & 0xFF], axis=1)
        data = raw.astype(np.uint8).tobytes()
    elif width == 1:
        data = interleaved.astype(np.uint8).tobytes()
    else:
        data = interleaved.astype(f"<i{width}").tobytes()
    block = channels * width
    if extensible:
        fmt = struct.pack("<HHIIHH", 0xFFFE, channels, rate, rate * block, block, bits)
        fmt += struct.pack("<HHI", 22, bits, 0) + struct.pack("<H", 1) + b"\x00" * 14
    else:
        fmt = struct.pack("<HHIIHH", 1, channels, rate, rate * block, block, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if extra_chunk:
        body += b"LIST" + struct.pack("<I", 3) + b"abc\x00"
    size = len(data) if data_size_override is None else data_size_override
    body += b"data" + struct.pack("<I", size) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


class FakeBucket:
    """In-memory stand-in for ranged HTTP reads."""

    def __init__(self, blob: bytes) -> None:
        self.blob = blob
        self.calls = 0

    def fetch(self, url: str, start: int, end: int) -> bytes:
        self.calls += 1
        return self.blob[start : end + 1]

    def file(self) -> io.BytesIO:
        return io.BytesIO(self.blob)


@pytest.fixture
def ramp() -> npt.NDArray[np.int64]:
    return np.arange(-1000, 1000, dtype=np.int64)
