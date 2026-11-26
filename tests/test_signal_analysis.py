from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bioacoustic_codec.signal.analysis import (
    band_power,
    dc_offset,
    event_windows,
    low_frequency_share,
    power_spectrum,
    snr_db,
    split_event_background,
)

RATE = 16000


def _tone(freq: float, seconds: float, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return amplitude * np.sin(2 * np.pi * freq * t)


def _noise(seconds: float, level: float, seed: int = 0) -> np.ndarray:
    return level * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def test_spectrum_peaks_at_the_tone_and_power_matches() -> None:
    x = _tone(1000.0, 2.0, amplitude=2.0) + 5.0  # the offset must not count
    f, p = power_spectrum(x, RATE)
    assert f[np.argmax(p)] == pytest.approx(1000.0, abs=RATE / 4096)
    assert band_power(x, RATE, (800.0, 1200.0)) == pytest.approx(2.0, rel=0.02)  # A^2 / 2
    assert band_power(x, RATE, (3000.0, 4000.0)) < 1e-6


def test_low_frequency_share_and_offset() -> None:
    x = _tone(50.0, 2.0, amplitude=3.0) + _tone(2000.0, 2.0, amplitude=1.0)
    assert low_frequency_share(x, RATE, 500.0) == pytest.approx(0.9, abs=0.01)
    assert dc_offset(_noise(1.0, 1.0)) == pytest.approx(0.0, abs=0.05)
    assert dc_offset(_noise(1.0, 1.0) + 3.0) == pytest.approx(3.0, abs=0.1)


def test_snr_of_a_known_event() -> None:
    x = _noise(5.0, 0.1)
    x[2 * RATE : 3 * RATE] += _tone(1000.0, 1.0)  # tone power 0.5, noise power 0.01: 17 dB
    full = snr_db(x, RATE, [(2.0, 3.0)], (0.0, RATE / 2))
    assert full == pytest.approx(10 * np.log10(0.5 / 0.01), abs=0.5)
    in_band = snr_db(x, RATE, [(2.0, 3.0)], (500.0, 1500.0))
    assert in_band is not None and full is not None and in_band > full + 5  # less noise in band


def test_snr_edge_cases() -> None:
    x = _noise(5.0, 0.1)
    assert snr_db(x, RATE, [(2.0, 2.05)], (0.0, 8000.0)) is None  # event too short
    assert snr_db(x, RATE, [(0.0, 5.0)], (0.0, 8000.0)) is None  # no background left
    assert snr_db(np.zeros(5 * RATE), RATE, [(2.0, 3.0)], (0.0, 8000.0)) is None
    quiet = x.copy()
    quiet[2 * RATE : 3 * RATE] *= 0.5
    assert snr_db(quiet, RATE, [(2.0, 3.0)], (0.0, 8000.0)) == float("-inf")


def test_split_respects_margin() -> None:
    x = np.arange(5 * RATE, dtype=float)
    event, background = split_event_background(x, RATE, [(2.0, 3.0)], margin_s=0.5)
    assert event.size == RATE
    assert background.size == 3 * RATE
    assert float(background[-1]) == 5 * RATE - 1
    assert int((background < 1.5 * RATE).sum()) == int(1.5 * RATE)


def test_event_windows_in_clip_time() -> None:
    ann = pd.DataFrame(
        {
            "Object": ["a", "a", "a", "b"],
            "FileBeginSec": [9.0, 12.0, 30.0, 11.0],
            "FileEndSec": [10.5, 13.0, 31.0, 12.0],
        }
    )
    assert event_windows(ann, "a", 10.0, 5.0) == [(0.0, 0.5), (2.0, 3.0)]
    assert event_windows(ann, "c", 10.0, 5.0) == []


def test_errors() -> None:
    with pytest.raises(ValueError, match="too short"):
        power_spectrum(np.ones(4), RATE)
    with pytest.raises(ValueError, match="outside"):
        band_power(_noise(1.0, 1.0), RATE, (0.0, 9000.0))
    with pytest.raises(ValueError, match="narrower"):
        band_power(_noise(1.0, 1.0), RATE, (1000.0, 1001.0))
    with pytest.raises(ValueError, match="silent"):
        low_frequency_share(np.zeros(RATE), RATE, 100.0)
    with pytest.raises(ValueError, match="constant"):
        dc_offset(np.ones(100))
