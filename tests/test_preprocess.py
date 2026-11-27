from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import resample_poly

from bioacoustic_codec.signal.preprocess import (
    PreprocessConfig,
    frame_rms,
    high_pass,
    level_gain,
    preprocess,
    reference_level,
    remove_offset,
)

RATE = 48000


def _tone(freq: float, seconds: float = 2.0, amplitude: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return amplitude * np.sin(2 * np.pi * freq * t)


def _noise(seconds: float = 2.0, level: float = 1.0, seed: int = 0) -> np.ndarray:
    return level * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def _db(a: np.ndarray, b: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(a**2)) / np.sqrt(np.mean(b**2))))


FILTER = PreprocessConfig(highpass_hz=300.0)
EDGE = int(0.02 * RATE)  # the filter cannot know what lies beyond the clip: 20 ms settle
INNER = slice(EDGE, -EDGE)


def test_offset_is_removed() -> None:
    y, offset = remove_offset(_noise() + 7.0)
    assert offset == pytest.approx(7.0, abs=0.05)
    assert abs(float(y.mean())) < 1e-12


@pytest.mark.parametrize("freq", [600.0, 1200.0, 5000.0, 20000.0])
def test_passband_is_untouched(freq: float) -> None:
    x = _tone(freq)
    y, _ = preprocess(x, RATE, FILTER)
    assert abs(_db(y[INNER], x[INNER])) < 0.05  # level (0.034 dB at twice the cut-off)
    assert float(np.max(np.abs(y[INNER] - x[INNER]))) < 5e-3  # waveform: no time shift either
    assert float(np.max(np.abs(y))) < 1.5  # edges stay bounded


@pytest.mark.parametrize(("freq", "minimum_db"), [(150.0, 40.0), (75.0, 90.0), (30.0, 150.0)])
def test_stopband_is_attenuated(freq: float, minimum_db: float) -> None:
    x = _tone(freq)
    y, _ = preprocess(x, RATE, FILTER)
    assert -_db(y[INNER], x[INNER]) > minimum_db


@pytest.mark.parametrize("cutoff", [50.0, 100.0, 300.0, 500.0])
def test_response_is_the_same_shape_at_every_cutoff(cutoff: float) -> None:
    config = PreprocessConfig(highpass_hz=cutoff)
    inner = slice(int(6 * RATE / cutoff), -int(6 * RATE / cutoff))  # six periods of the cut-off
    for ratio, expected, tolerance in ((1.0, -6.02, 0.1), (0.5, -48.2, 1.0), (2.0, -0.034, 0.02)):
        x = _tone(cutoff * ratio, seconds=4.0)
        y, _ = preprocess(x, RATE, config)
        assert _db(y[inner], x[inner]) == pytest.approx(expected, abs=tolerance)
        assert np.isfinite(y).all()


def test_no_time_shift_on_a_click() -> None:
    x = np.zeros(RATE)
    x[RATE // 2] = 1.0
    y, _ = preprocess(x, RATE, FILTER)
    assert int(np.argmax(np.abs(y))) == RATE // 2


def test_huge_offset_leaves_no_edge_transient() -> None:
    clean = _tone(2000.0, amplitude=1e-3)
    y, info = preprocess(clean + 0.5, RATE, FILTER)  # offset 700 times the signal
    assert info.offset == pytest.approx(0.5, abs=1e-4)
    edge = slice(0, RATE // 100)
    assert float(np.max(np.abs(y[edge]))) < 1.2e-3
    assert float(np.max(np.abs(y[-RATE // 100 :]))) < 1.2e-3
    assert float(np.max(np.abs(y[INNER] - clean[INNER]))) < 2e-6


def test_edges_match_a_filter_that_sees_the_context() -> None:
    """Ground truth: filter a longer recording, then cut. Only the first 20 ms may differ."""
    rng = np.random.default_rng(3)
    t = np.arange(4 * RATE) / RATE
    tones = [(40, 0.9), (90, 0.6), (180, 0.5), (450, 0.4), (900, 0.7), (2500, 0.3), (9000, 0.2)]
    parts = [a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f, a in tones]
    long = np.sum(parts, axis=0) + 0.3 * rng.standard_normal(t.size) + 2.0
    truth, _ = preprocess(long, RATE, FILTER)
    truth = truth[RATE : 3 * RATE]
    cut, _ = preprocess(long[RATE : 3 * RATE], RATE, FILTER)
    scale = float(np.sqrt(np.mean(truth**2)))
    error = np.abs(cut - truth) / scale
    assert float(np.max(error[INNER])) < 1e-3
    assert float(np.max(error)) < 1.0  # mild low-frequency content: the edge error stays small


def test_edge_error_with_strong_low_frequency_noise_is_confined() -> None:
    """With far more power below the cut-off than above, the edges are wrong but only there."""
    rng = np.random.default_rng(5)
    white = rng.standard_normal(4 * RATE)
    red = np.cumsum(white) / 50  # power concentrated at low frequency
    long = red + 0.01 * rng.standard_normal(4 * RATE)
    truth, _ = preprocess(long, RATE, FILTER)
    truth = truth[RATE : 3 * RATE]
    cut, _ = preprocess(long[RATE : 3 * RATE], RATE, FILTER)
    scale = float(np.sqrt(np.mean(truth**2)))
    error = np.abs(cut - truth) / scale
    assert float(np.max(error[INNER])) < 1e-3  # identical beyond 20 ms
    assert float(np.max(error)) > 0.5  # the edge itself is not trustworthy: documented


def test_slow_drift_at_the_edges_stays_bounded() -> None:
    x = _tone(2000.0, amplitude=1e-3) + _tone(3.0, amplitude=0.3)  # drift ends away from zero
    y, _ = preprocess(x, RATE, FILTER)
    assert float(np.max(np.abs(y))) < 3e-3


@pytest.mark.parametrize("method", ["rms", "floor"])
def test_level_reaches_the_target(method: str) -> None:
    config = PreprocessConfig(highpass_hz=300.0, level=method, target_db=-25.0)  # type: ignore[arg-type]
    y, info = preprocess(_noise(level=1e-4), RATE, config)
    assert not info.limited and not info.silent
    level = reference_level(y, RATE, method)  # type: ignore[arg-type]
    assert 20 * np.log10(level) == pytest.approx(-25.0, abs=0.01)
    assert info.gain_db > 40


def test_peak_method_and_ceiling() -> None:
    y, info = preprocess(_noise(level=1e-3), RATE, PreprocessConfig(level="peak"))
    assert float(np.abs(y).max()) == pytest.approx(0.7, abs=1e-9)
    assert not info.limited
    click = _noise(level=1e-4)
    click[RATE] = 0.5  # one sample 5000 times above the background
    y, info = preprocess(click, RATE, PreprocessConfig(level="rms"))
    assert info.limited
    assert float(np.abs(y).max()) == pytest.approx(0.7, abs=1e-9)  # the click sits on the ceiling
    assert 20 * np.log10(reference_level(y, RATE, "rms")) < -25.0  # so the clip ends below target


@pytest.mark.parametrize("target_rate", [44100, 24000, 16000])
@pytest.mark.parametrize("method", ["rms", "floor", "peak"])
def test_no_sample_exceeds_full_scale_after_resampling(target_rate: int, method: str) -> None:
    """Each system gets the clip resampled to its rate; the ceiling leaves room for that."""
    config = PreprocessConfig(highpass_hz=300.0, level=method, target_db=-10.0)  # type: ignore[arg-type]
    worst = 0.0
    for seed in range(20):
        x = _noise(seconds=1.0, level=1e-3, seed=seed)
        x[RATE // 3] += 0.05 * (-1) ** seed  # a click as well
        y, _ = preprocess(x, RATE, config)
        worst = max(worst, float(np.max(np.abs(resample_poly(y, target_rate // 100, RATE // 100)))))
    assert worst < 1.0


@pytest.mark.parametrize("method", ["rms", "floor", "peak"])
def test_output_does_not_depend_on_input_gain_or_offset(method: str) -> None:
    config = PreprocessConfig(highpass_hz=300.0, level=method)  # type: ignore[arg-type]
    x = _noise(level=1e-3) + _tone(1500.0, amplitude=3e-3)
    a, _ = preprocess(x, RATE, config)
    b, info = preprocess(100.0 * x + 0.3, RATE, config)
    assert float(np.max(np.abs(a - b))) < 1e-6
    assert info.offset == pytest.approx(0.3, abs=0.01)


@pytest.mark.parametrize("method", ["rms", "floor", "peak"])
def test_level_step_is_idempotent(method: str) -> None:
    config = PreprocessConfig(level=method)  # type: ignore[arg-type]
    once, _ = preprocess(_noise(level=1e-3), RATE, config)
    twice, info = preprocess(once, RATE, config)
    assert float(np.max(np.abs(once - twice))) < 1e-9
    assert abs(info.gain_db) < 1e-6


def test_floor_level_ignores_a_loud_event() -> None:
    quiet = _noise(seconds=5.0, level=1e-3)
    loud = quiet.copy()
    loud[2 * RATE : 3 * RATE] += _tone(2000.0, seconds=1.0, amplitude=0.05)
    floor = [reference_level(v, RATE, "floor") for v in (quiet, loud)]
    rms = [reference_level(v, RATE, "rms") for v in (quiet, loud)]
    assert 20 * np.log10(floor[1] / floor[0]) < 0.5  # the event barely moves the floor
    assert 20 * np.log10(rms[1] / rms[0]) > 20  # but it sets the clip RMS


def test_silent_and_degenerate_inputs() -> None:
    y, info = preprocess(
        np.full(RATE, 0.25), RATE, PreprocessConfig(highpass_hz=300.0, level="rms")
    )
    assert info.silent and not np.any(y)
    y, info = preprocess(np.zeros(RATE), RATE, PreprocessConfig())
    assert info.silent and info.gain_db == 0.0
    with pytest.raises(ValueError, match="empty"):
        preprocess(np.array([]), RATE, FILTER)
    with pytest.raises(ValueError, match="non-finite"):
        preprocess(np.array([0.0, np.nan, 1.0]), RATE, FILTER)
    with pytest.raises(ValueError, match="Nyquist"):
        high_pass(np.ones(100), RATE, 24000.0)
    with pytest.raises(ValueError, match="too short"):
        high_pass(np.ones(1), RATE, 300.0)
    with pytest.raises(ValueError, match="no reference level"):
        reference_level(np.ones(10), RATE, "none")


def test_floor_survives_a_half_empty_clip_and_a_long_event() -> None:
    background = _noise(seconds=5.0, level=1e-3)
    expected = reference_level(background, RATE, "floor")
    half_empty = background.copy()
    half_empty[: 3 * RATE] = 0.0  # 3 s of 5 hold nothing
    assert reference_level(half_empty, RATE, "floor") == pytest.approx(expected, rel=0.05)
    long_event = background.copy()
    long_event[: int(3.5 * RATE)] += _tone(2000.0, seconds=3.5, amplitude=0.05)  # 70 % of the clip
    assert reference_level(long_event, RATE, "floor") == pytest.approx(expected, rel=0.1)
    gain, limited, silent = level_gain(half_empty, RATE, PreprocessConfig(level="floor"))
    assert not silent and not limited
    assert 20 * np.log10(gain * expected) == pytest.approx(-25.0, abs=0.5)


def test_short_clip_and_frames() -> None:
    y, _ = preprocess(
        _noise(seconds=0.02), RATE, PreprocessConfig(highpass_hz=300.0, level="floor")
    )
    assert np.isfinite(y).all() and y.size == int(0.02 * RATE)
    assert frame_rms(np.ones(10), RATE).shape == (1,)
    assert frame_rms(np.ones(RATE), RATE).shape == (20,)


def test_config_ident_is_stable_and_sensitive() -> None:
    a, b = PreprocessConfig(highpass_hz=300.0), PreprocessConfig(highpass_hz=300.0)
    assert a.ident == b.ident and len(a.ident) == 12
    assert PreprocessConfig(highpass_hz=200.0).ident != a.ident
    assert PreprocessConfig(highpass_hz=300.0, level="floor").ident != a.ident
    # settings that cannot change the output do not change the identifier
    assert (
        PreprocessConfig(level="peak", target_db=-10.0).ident
        == PreprocessConfig(level="peak").ident
    )
    assert PreprocessConfig(target_db=-10.0, peak_ceiling=0.5).ident == PreprocessConfig().ident
    # the identifier written in the protocol, whichever way the numbers are spelt
    protocol = PreprocessConfig(highpass_hz=200, level="floor", target_db=-45)
    assert protocol.ident == "dc9b97ae7bfd"
    assert (
        PreprocessConfig(highpass_hz=200.0, level="floor", target_db=-45.0).ident == protocol.ident
    )
