from __future__ import annotations

import numpy as np
import pytest

from bioacoustic_codec.signal.quality import (
    Limits,
    as_record,
    assess,
    content_hash,
    flags,
    longest_constant_run_s,
    saturated_fraction,
    spread_in_steps,
)

RATE = 48000


def _noise(seconds: float = 1.0, level: float = 0.1, seed: int = 0) -> np.ndarray:
    return level * np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def test_clean_noise_passes_every_check() -> None:
    q = assess(_noise(5.0), RATE)
    assert flags(q, expected_s=5.0) == []
    assert q.seconds == 5.0 and not q.silent
    assert q.saturated_fraction == 0.0
    assert q.longest_constant_run_s <= 2 / RATE
    assert set(as_record(q)) >= {"content_hash", "spread_in_steps"}


def test_saturation_is_found_at_any_rail() -> None:
    x = _noise(level=0.1)
    for rail in (1.0, 0.2):  # full scale, or a recorder that saturates lower
        clipped = np.clip(x * 5, -rail, rail)
        q = assess(clipped, RATE)
        assert q.saturated_fraction > 0.01
        assert "saturated" in flags(q, 1.0)
    assert saturated_fraction(np.zeros(100)) == 0.0
    one_peak = _noise()
    one_peak[100] = 3.0  # a single extreme sample is not saturation
    assert saturated_fraction(one_peak) == 0.0
    few_levels = np.round(_noise(level=0.3 / 32767) * 32767) / 32767  # 0.3 step of spread
    assert np.unique(few_levels).size < 16
    assert saturated_fraction(few_levels) == 0.0
    assert flags(assess(few_levels, RATE), 1.0) == ["coarse"]


def test_checks_need_the_source_samples() -> None:
    """After resampling, a saturated, held or coarse source can no longer be recognised."""
    from scipy.signal import resample_poly

    source_rate = 16000
    x = _noise(level=0.5)[: source_rate * 1]
    saturated = np.clip(x, -0.2, 0.2)
    held = _noise(level=0.1)[:source_rate].copy()
    held[4000:5600] = held[4000]  # 100 ms
    coarse = np.round(_noise(level=1.5 / 32767)[:source_rate] * 32767) / 32767
    assert "saturated" in flags(assess(saturated, source_rate), 1.0)
    assert "dropout" in flags(assess(held, source_rate), 1.0)
    assert "coarse" in flags(assess(coarse, source_rate), 1.0)
    for clip in (saturated, held, coarse):
        resampled = resample_poly(clip, 3, 1)
        assert flags(assess(resampled, 3 * source_rate), 1.0) == []  # all three are missed


def test_dropout_is_found() -> None:
    x = _noise(2.0)
    x[RATE : RATE + RATE // 10] = x[RATE]  # 100 ms held value
    assert longest_constant_run_s(x, RATE) == pytest.approx(0.1, abs=1e-3)
    assert flags(assess(x, RATE), 2.0) == ["dropout"]
    assert longest_constant_run_s(np.array([1.0]), RATE) == 1 / RATE


def test_coarse_quantisation_is_found() -> None:
    fine = _noise(level=1e-4)
    coarse = np.round(fine * 32767 / 2) * 2 / 32767  # about 1.6 steps of spread
    assert spread_in_steps(coarse) < 4
    assert "coarse" in flags(assess(coarse, RATE), 1.0)
    assert spread_in_steps(np.round(_noise(level=0.1) * 32767) / 32767) > 1000
    assert spread_in_steps(np.full(10, 0.3)) == 0.0


def test_short_and_silent_clips() -> None:
    assert flags(assess(_noise(4.0), RATE), expected_s=5.0) == ["short"]
    silent = assess(np.full(RATE, 0.25), RATE)
    assert silent.silent and flags(silent, 1.0) == ["silent"]
    assert flags(assess(_noise(1.0), RATE), 1.0, Limits(min_spread_in_steps=1e9)) == ["coarse"]


def test_hash_finds_identical_audio_only() -> None:
    x = _noise()
    assert content_hash(x) == content_hash(x.copy())
    assert content_hash(x) != content_hash(_noise(seed=1))
    assert content_hash(x) != content_hash(x * 1.01)


def test_empty_input() -> None:
    for fn in (
        saturated_fraction,
        lambda v: longest_constant_run_s(v, RATE),
        lambda v: assess(v, RATE),
    ):
        with pytest.raises(ValueError, match="empty"):
            fn(np.array([]))


def test_saturation_on_both_asymmetric_rails_is_fully_counted() -> None:
    x = np.round(_noise(level=0.5) * 32767) / 32767
    clipped = np.clip(x, -32768 / 32767, 1.0)
    clipped[clipped >= 0.3] = 1.0  # positive rail
    clipped[clipped <= -0.3] = -32768 / 32767  # negative rail, one step further out
    on_rails = np.count_nonzero(clipped == 1.0) + np.count_nonzero(clipped == -32768 / 32767)
    assert saturated_fraction(clipped) == pytest.approx(on_rails / clipped.size)
