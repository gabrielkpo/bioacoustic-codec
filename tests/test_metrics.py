from __future__ import annotations

import numpy as np
import pytest

from bioacoustic_codec.eval.metrics import align, band_pass, mel_distance, mel_filterbank, si_sdr

RATE = 48000


def _tone(freq: float, seconds: float = 1.0, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return np.sin(2 * np.pi * freq * t)


def _noisy(x: np.ndarray, level: float, seed: int = 0) -> np.ndarray:
    return x + level * np.random.default_rng(seed).standard_normal(x.size)


def test_identical_signals_are_perfect() -> None:
    x = _tone(3000.0) + _tone(15000.0)
    assert si_sdr(x, x) == float("inf")
    assert mel_distance(x, x, RATE) == 0.0
    assert mel_distance(x, x, RATE, band=(12000.0, 22000.0)) == 0.0


def test_metrics_degrade_monotonically_with_noise() -> None:
    x = _tone(3000.0) + 0.5 * _tone(15000.0)
    levels = [0.001, 0.01, 0.1, 1.0]
    sdr = [si_sdr(x, _noisy(x, s)) for s in levels]
    mel = [mel_distance(x, _noisy(x, s), RATE) for s in levels]
    assert sdr == sorted(sdr, reverse=True)
    assert mel == sorted(mel)


def test_si_sdr_known_value_and_scale_invariance() -> None:
    x = _tone(1000.0)
    noise = np.random.default_rng(1).standard_normal(x.size)
    noise -= (noise @ x) / (x @ x) * x  # orthogonal to the signal
    noise *= np.sqrt((x @ x) / (noise @ noise)) / 10  # 20 dB below
    assert si_sdr(x, x + noise) == pytest.approx(20.0, abs=0.05)
    assert si_sdr(x, 0.3 * (x + noise)) == pytest.approx(20.0, abs=0.05)


def _floor(n: int, level: float = 0.01) -> np.ndarray:
    return level * np.random.default_rng(7).standard_normal(n)


def test_band_isolates_the_damage() -> None:
    low, high = _tone(3000.0), _tone(16000.0)
    floor = _floor(low.size)  # real recordings have a noise floor that masks window leakage
    x = low + high + floor
    lost = low + floor  # the high tone is removed entirely
    in_band = mel_distance(x, lost, RATE, band=(12000.0, 22000.0))
    out_of_band = mel_distance(x, lost, RATE, band=(0.0, 12000.0))
    assert in_band > 10 * out_of_band
    assert si_sdr(x, lost, RATE, band=(0.0, 12000.0)) > 40.0
    assert si_sdr(x, lost, RATE, band=(12000.0, 22000.0)) < 0.0


def test_align_and_errors() -> None:
    r, e = align(np.ones(10), np.ones(7))
    assert r.size == e.size == 7
    with pytest.raises(ValueError, match="empty"):
        align(np.ones(3), np.array([]))
    with pytest.raises(ValueError, match="silent"):
        si_sdr(np.zeros(100), np.ones(100))
    assert si_sdr(_tone(100.0), np.zeros(RATE)) == float("-inf")
    with pytest.raises(ValueError, match="outside"):
        band_pass(np.ones(100), RATE, (0.0, 30000.0))
    with pytest.raises(ValueError, match="outside"):
        mel_filterbank(512, RATE, 8, (5000.0, 1000.0))
    with pytest.raises(ValueError, match="shorter"):
        mel_distance(np.ones(100), np.ones(100), RATE)


def test_band_pass_edges_and_filterbank_shape() -> None:
    x = _tone(1000.0) + _tone(20000.0)
    assert band_pass(x, RATE, (0.0, RATE / 2)) is x
    high = band_pass(x, RATE, (12000.0, RATE / 2))
    mid = band_pass(x, RATE, (500.0, 2000.0))
    assert np.std(high - _tone(20000.0)[: high.size]) < 0.05
    assert np.std(mid - _tone(1000.0)[: mid.size]) < 0.05
    fb = mel_filterbank(1024, RATE, 32, (0.0, 12000.0))
    assert fb.shape == (32, 513)
    assert fb[:, 300:].sum() == 0.0  # nothing above 12 kHz (bin 256)
    assert (fb.sum(axis=1) > 0).all()


def test_quiet_signals_are_measured_like_loud_ones() -> None:
    low, high = _tone(3000.0), _tone(16000.0)
    floor = _floor(low.size)
    loud = mel_distance(low + high + floor, low + floor, RATE, band=(12000.0, 22000.0))
    gain = 1e-3  # quiet hydrophone level
    quiet = mel_distance(
        gain * (low + high + floor), gain * (low + floor), RATE, band=(12000.0, 22000.0)
    )
    assert quiet == pytest.approx(loud, rel=0.1)


def test_empty_filters_do_not_dilute() -> None:
    x = _tone(3000.0)
    y = 0.1 * x  # every band is 1 in log10 below, wherever there is energy above the floor
    assert mel_distance(x, y, RATE, windows=(256,)) == pytest.approx(
        mel_distance(x, y, RATE, windows=(2048,)), abs=0.25
    )
