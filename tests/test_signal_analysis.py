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


# ---- which bands events add energy to: checked against simulations of known truth

SIM_RATE = 48000
SIM_EDGES = np.unique(
    np.concatenate([np.geomspace(20.0, 24000.0, 28), [0.0, 100.0, 200.0, 300.0, 500.0]])
)
CANDIDATES = [100.0, 200.0, 300.0, 500.0]


def _band_noise(rng: np.random.Generator, n: int, low: float, high: float) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SIM_RATE)
    spectrum[(f < low) | (f > high)] = 0
    y = np.fft.irfft(spectrum, n)
    return np.asarray(y / y.std())


def _simulate(
    seed: int, low_share: float, swing_db: float, low_band: tuple[float, float] | None
) -> list[np.ndarray]:
    """One gain vector per file, for calls in 1-4 kHz plus, optionally, a part in ``low_band``.

    The background has ``low_share`` of its power below 80 Hz, and that part drifts by
    ``swing_db`` within a clip, as vessel and flow noise do. The call is 12 dB below
    the whole background.
    """
    from bioacoustic_codec.signal.analysis import event_gain_db

    rng = np.random.default_rng(seed)
    n = 5 * SIM_RATE
    t = np.arange(n) / SIM_RATE
    files = []
    for _ in range(60):
        phase, speed = rng.uniform(0, 6), rng.uniform(0.1, 0.4)
        drift = 10 ** (swing_db / 20 * np.sin(2 * np.pi * speed * t + phase))
        red = _band_noise(rng, n, 5.0, 80.0) * drift * np.sqrt(low_share)
        x = red + _band_noise(rng, n, 80.0, 20000.0) * np.sqrt(1 - low_share)
        begin = rng.uniform(1.2, 2.5)
        event = (begin, begin + 0.8)
        on = (t >= event[0]) & (t < event[1])
        call = _band_noise(rng, n, 1000.0, 4000.0)
        if low_band:
            call = np.sqrt(0.8) * call + np.sqrt(0.2) * _band_noise(rng, n, *low_band)
        files += event_gain_db(x + 0.25 * call * on, SIM_RATE, [event], [event], SIM_EDGES)
    return files


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(("low_share", "swing_db"), [(0.77, 3.0), (0.77, 6.0), (0.97, 6.0)])
def test_drifting_low_frequency_noise_is_not_taken_for_call_energy(
    seed: int, low_share: float, swing_db: float
) -> None:
    from bioacoustic_codec.signal.analysis import band_evidence, highest_cutoff_below_events

    evidence = band_evidence(_simulate(seed, low_share, swing_db, None), resamples=500)
    lower, upper = SIM_EDGES[:-1], SIM_EDGES[1:]
    assert not evidence.carries_events[upper <= 900.0].any()  # nothing below the call
    assert evidence.carries_events[(lower >= 1000.0) & (upper <= 4000.0)].all()  # the call is seen
    assert highest_cutoff_below_events(evidence.carries_events, SIM_EDGES, CANDIDATES) == 500.0


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    ("low_band", "expected"), [((320.0, 480.0), 300.0), ((120.0, 190.0), 100.0)]
)
def test_a_low_frequency_part_of_the_call_lowers_the_cutoff(
    seed: int, low_band: tuple[float, float], expected: float
) -> None:
    from bioacoustic_codec.signal.analysis import band_evidence, highest_cutoff_below_events

    evidence = band_evidence(_simulate(seed, 0.77, 3.0, low_band), resamples=500)
    assert highest_cutoff_below_events(evidence.carries_events, SIM_EDGES, CANDIDATES) == expected


def test_evidence_and_cutoff_edge_cases() -> None:
    from bioacoustic_codec.signal.analysis import (
        adjacent_background,
        band_evidence,
        band_powers,
        event_gain_db,
        highest_cutoff_below_events,
    )

    near = adjacent_background((2.0, 3.0), [(2.0, 3.0)], 5.0)
    assert np.allclose(near, [(0.9, 1.9), (3.1, 4.1)])
    assert np.allclose(adjacent_background((2.0, 3.0), [(2.0, 3.0), (3.5, 3.6)], 5.0), [(0.9, 1.9)])
    assert adjacent_background((0.5, 1.5), [(0.5, 1.5)], 2.0) == []
    rng = np.random.default_rng(0)
    x = _band_noise(rng, 2 * SIM_RATE, 1000.0, 2000.0)
    p = band_powers(x, SIM_RATE, (0.0, 2.0), [0.0, 500.0, 3000.0, 24000.0])
    assert p[1] == pytest.approx(1.0, rel=0.05) and p[0] < 1e-3 and p[2] < 1e-3
    with pytest.raises(ValueError, match="shorter"):
        band_powers(x, SIM_RATE, (0.0, 0.01), [0.0, 500.0])
    assert event_gain_db(x, SIM_RATE, [(0.9, 0.95)], [(0.9, 0.95)], SIM_EDGES) == []  # too short
    assert event_gain_db(x, SIM_RATE, [(0.1, 1.9)], [(0.1, 1.9)], SIM_EDGES) == []  # no background
    empty_band = event_gain_db(x, SIM_RATE, [(0.8, 1.2)], [(0.8, 1.2)], [0.0, 500.0, 3000.0])
    assert np.isfinite(empty_band[0][1])
    few = band_evidence(np.ones((5, 3)) * 6.0)  # fewer units than required
    assert not few.carries_events.any() and np.isnan(few.median_db).all()
    strong = band_evidence(np.ones((20, 3)) * [0.0, 6.0, np.nan], resamples=50)
    assert strong.carries_events.tolist() == [False, True, False]
    edges = [0.0, 100.0, 300.0, 500.0, 1000.0]
    assert (
        highest_cutoff_below_events([False, False, True, True], edges, [100.0, 300.0, 500.0])
        == 300.0
    )
    assert highest_cutoff_below_events([True, False, False, False], edges, [100.0, 300.0]) is None
    with pytest.raises(ValueError, match="not a band edge"):
        highest_cutoff_below_events([False] * 4, edges, [250.0])
