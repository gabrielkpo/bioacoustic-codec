from __future__ import annotations

import numpy as np
import pytest

from bioacoustic_codec.eval.pooling import longest_free_stretch
from bioacoustic_codec.eval.reconstruction import reconstruction_scores

RATE = 24000
BANDS = {"common": (200.0, 12000.0)}


def _signal(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(2 * RATE) / RATE
    return 0.01 * rng.standard_normal(t.size) + 0.02 * np.sin(2 * np.pi * 2000 * t)


def test_identical_signals_score_perfectly() -> None:
    x = _signal()
    scores = reconstruction_scores(x, x, RATE, 200.0, BANDS)
    assert scores["mel/common"] == 0.0
    assert scores["si_sdr/common"] == float("inf")


def test_noise_below_the_cutoff_does_not_count_but_noise_above_does() -> None:
    x = _signal()
    t = np.arange(x.size) / RATE
    hum = x + 0.05 * np.sin(2 * np.pi * 60 * t)  # louder than the signal, below the cut-off
    hiss = x + 0.003 * np.random.default_rng(1).standard_normal(x.size)
    with_hum = reconstruction_scores(x, hum, RATE, 200.0, BANDS)
    with_hiss = reconstruction_scores(x, hiss, RATE, 200.0, BANDS)
    assert with_hum["mel/common"] < 0.1 * with_hiss["mel/common"]
    assert with_hum["si_sdr/common"] > with_hiss["si_sdr/common"] + 20


def test_bands_are_clamped_and_lengths_aligned() -> None:
    x = _signal()
    wide = reconstruction_scores(x, x[:-50] * 0.9, RATE, 200.0, {"all": (0.0, 20000.0)})
    exact = reconstruction_scores(x, x[:-50] * 0.9, RATE, 200.0, {"all": (200.0, 12000.0)})
    assert wide == pytest.approx(exact)
    assert wide["si_sdr/all"] > 60  # a gain alone is not a distortion for SI-SDR
    assert wide["mel/all"] > 0.0


def test_longest_free_stretch() -> None:
    assert longest_free_stretch([], 5.0) == (0.0, 5.0)
    assert longest_free_stretch([(2.0, 3.0)], 5.0) == pytest.approx((0.0, 1.8))
    assert longest_free_stretch([(0.5, 1.0)], 5.0) == pytest.approx((1.2, 5.0))
    assert longest_free_stretch([(1.0, 1.5), (3.0, 4.6)], 5.0) == pytest.approx((1.7, 2.8))
    assert longest_free_stretch([(0.6, 4.4)], 5.0) is None  # 0.4 s on each side only
    assert longest_free_stretch([(2.0, 3.0)], 5.0, min_s=2.0) is None
    overlapping = longest_free_stretch([(1.0, 2.5), (2.0, 3.0), (2.2, 2.4)], 6.0)
    assert overlapping == pytest.approx((3.2, 6.0))
