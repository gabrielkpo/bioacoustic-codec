"""Read a time segment of a remote WAV or FLAC file as mono float32."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
import numpy.typing as npt
import soundfile as sf

from bioacoustic_codec.data.remote import Fetch, RangeFile, http_range, object_url

PCM = 1
IEEE_FLOAT = 3
EXTENSIBLE = 0xFFFE


@dataclass(frozen=True)
class WavLayout:
    """Where the samples of a WAV file are and how they are encoded."""

    sample_rate: int
    channels: int
    bits: int
    float_samples: bool
    data_offset: int
    data_size: int

    @property
    def frame_bytes(self) -> int:
        return self.channels * self.bits // 8

    @property
    def frames(self) -> int:
        return self.data_size // self.frame_bytes


def parse_wav_header(f: BinaryIO, file_size: int) -> WavLayout:
    """Parse RIFF chunks up to ``data``.

    The size field of the ``data`` chunk is ignored when it does not fit the file,
    which happens for recordings over 4 GiB written as plain RIFF.
    """
    f.seek(0)
    head = f.read(12)
    if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fmt: tuple[int, int, int, int] | None = None
    pos = 12
    while pos + 8 <= file_size:
        f.seek(pos)
        chunk_id, chunk_size = struct.unpack("<4sI", f.read(8))
        if chunk_id == b"fmt ":
            raw = f.read(min(chunk_size, 40))
            tag, channels, rate = struct.unpack("<HHI", raw[:8])
            bits = struct.unpack("<H", raw[14:16])[0]
            if tag == EXTENSIBLE and len(raw) >= 26:
                tag = struct.unpack("<H", raw[24:26])[0]
            fmt = (tag, channels, rate, bits)
        elif chunk_id == b"data":
            if fmt is None:
                raise ValueError("data chunk before fmt chunk")
            tag, channels, rate, bits = fmt
            if tag not in (PCM, IEEE_FLOAT):
                raise ValueError(f"unsupported WAV format tag: {tag}")
            offset = pos + 8
            remaining = file_size - offset
            size = chunk_size if 0 < chunk_size <= remaining else remaining
            return WavLayout(rate, channels, bits, tag == IEEE_FLOAT, offset, size)
        pos += 8 + chunk_size + (chunk_size & 1)
    raise ValueError("no data chunk found")


def _decode(raw: bytes, layout: WavLayout) -> npt.NDArray[np.float32]:
    width = layout.bits // 8
    if layout.float_samples:
        if layout.bits != 32:
            raise ValueError(f"unsupported float width: {layout.bits}")
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints & 0x800000, ints - (1 << 24), ints)
        samples = (ints / float(1 << 23)).astype(np.float32)
    elif width in (2, 4):
        ints = np.frombuffer(raw, dtype=f"<i{width}")
        samples = (ints / float(1 << (layout.bits - 1))).astype(np.float32)
    elif width == 1:
        samples = ((np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128) / 128.0).astype(
            np.float32
        )
    else:
        raise ValueError(f"unsupported sample width: {layout.bits}")
    frames = samples.reshape(-1, layout.channels)
    return np.asarray(frames.mean(axis=1, dtype=np.float32), dtype=np.float32)


def read_wav_segment(
    f: BinaryIO, file_size: int, start_s: float, duration_s: float
) -> tuple[npt.NDArray[np.float32], int]:
    layout = parse_wav_header(f, file_size)
    first = max(0, int(start_s * layout.sample_rate))
    count = max(0, min(int(duration_s * layout.sample_rate), layout.frames - first))
    f.seek(layout.data_offset + first * layout.frame_bytes)
    raw = f.read(count * layout.frame_bytes)
    raw = raw[: len(raw) // layout.frame_bytes * layout.frame_bytes]
    return _decode(raw, layout), layout.sample_rate


def read_soundfile_segment(
    f: BinaryIO, start_s: float, duration_s: float
) -> tuple[npt.NDArray[np.float32], int]:
    with sf.SoundFile(f) as s:
        rate = int(s.samplerate)
        first = max(0, min(int(start_s * rate), int(s.frames)))
        s.seek(first)
        data = s.read(int(duration_s * rate), dtype="float32", always_2d=True)
    return np.asarray(data.mean(axis=1), dtype=np.float32), rate


def read_segment(
    name: str,
    size: int,
    start_s: float,
    duration_s: float,
    fetch: Fetch = http_range,
) -> tuple[npt.NDArray[np.float32], int, int]:
    """Read ``duration_s`` seconds from ``start_s`` of a bucket object.

    Returns (mono samples, sample rate, bytes transferred).
    """
    f = RangeFile(object_url(name), size, fetch=fetch)
    reader = io.BufferedReader(f, buffer_size=1 << 16)
    if name.lower().endswith(".wav"):
        samples, rate = read_wav_segment(reader, size, start_s, duration_s)
    else:
        samples, rate = read_soundfile_segment(reader, start_s, duration_s)
    return samples, rate, f.bytes_fetched
