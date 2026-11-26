from __future__ import annotations

import io

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

from bioacoustic_codec.data.audio import parse_wav_header, read_segment, read_wav_segment
from tests.conftest import FakeBucket, make_wav


@pytest.mark.parametrize("bits", [8, 16, 24, 32])
def test_wav_decodes_each_width(bits: int) -> None:
    rate = 1000
    scale = 1 << (bits - 1)
    values = np.array([0, scale // 2, -scale // 2, scale - 1], dtype=np.int64)
    if bits == 8:
        values = values + 128
    blob = make_wav(values, rate, bits)
    samples, sr = read_wav_segment(io.BytesIO(blob), len(blob), 0, 1)
    assert sr == rate
    assert samples.dtype == np.float32
    assert samples[0] == pytest.approx(0.0, abs=1e-2)
    assert samples[1] == pytest.approx(0.5, abs=1e-2)
    assert samples[2] == pytest.approx(-0.5, abs=1e-2)


def test_wav_segment_offset_stereo_extensible(ramp: npt.NDArray[np.int64]) -> None:
    blob = make_wav(ramp, 100, 16, channels=2, extensible=True, extra_chunk=True)
    samples, _ = read_wav_segment(io.BytesIO(blob), len(blob), 1.0, 0.5)
    expected = ramp[100:150] / 32768.0
    np.testing.assert_allclose(samples, expected, atol=1e-6)


def test_wav_oversized_data_field_is_clamped(ramp: npt.NDArray[np.int64]) -> None:
    blob = make_wav(ramp, 100, 16, data_size_override=0xFFFFFFFF)
    layout = parse_wav_header(io.BytesIO(blob), len(blob))
    assert layout.frames == len(ramp)
    samples, _ = read_wav_segment(io.BytesIO(blob), len(blob), 19.5, 5)
    assert len(samples) == 50


@pytest.mark.parametrize(
    "blob",
    [b"NOPE" + b"\x00" * 40, make_wav(np.zeros(4, np.int64), 8, 16)[:36]],
)
def test_wav_rejects_bad_files(blob: bytes) -> None:
    with pytest.raises(ValueError):
        parse_wav_header(io.BytesIO(blob), len(blob))


def test_read_segment_wav_over_fake_bucket(ramp: npt.NDArray[np.int64]) -> None:
    blob = make_wav(ramp, 100, 24)
    bucket = FakeBucket(blob)
    samples, rate, fetched = read_segment("p/audio/x.wav", len(blob), 2.0, 1.0, bucket.fetch)
    assert rate == 100
    np.testing.assert_allclose(samples, ramp[200:300] / float(1 << 23), atol=1e-6)
    assert 0 < fetched <= len(blob)


def test_read_segment_flac_over_fake_bucket() -> None:
    rate = 8000
    tone = (0.5 * np.sin(np.arange(rate * 3) / 10)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, rate, format="FLAC")
    blob = buf.getvalue()
    bucket = FakeBucket(blob)
    samples, sr, _ = read_segment("p/audio/x.flac", len(blob), 1.0, 1.0, bucket.fetch)
    assert sr == rate
    np.testing.assert_allclose(samples, tone[rate : 2 * rate], atol=1e-3)
