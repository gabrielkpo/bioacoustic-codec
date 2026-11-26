from __future__ import annotations

import numpy as np
import pytest

from bioacoustic_codec.eval.features import log_mel_frames
from bioacoustic_codec.eval.pooling import call_window, frame_centres, pool, select

CLIP = 5.0


def test_call_window_picks_the_central_call_and_widens_short_ones() -> None:
    assert call_window([], CLIP) is None
    assert call_window([(2.0, 3.2)], CLIP) == pytest.approx((2.0, 3.2))  # long enough: kept
    assert call_window([(2.4, 2.6)], CLIP) == pytest.approx((2.25, 2.75))  # widened to 0.5 s
    assert call_window([(0.2, 0.4), (2.3, 2.9), (4.5, 4.9)], CLIP) == pytest.approx((2.3, 2.9))
    assert call_window([(0.0, 0.1)], CLIP) == pytest.approx((0.0, 0.5))  # shifted inside the clip
    # a clip cut at the start of its file: its own call is not in the middle
    both = [(0.6, 1.4), (2.3, 2.9)]
    assert call_window(both, CLIP) == pytest.approx((2.3, 2.9))
    assert call_window(both, CLIP, target_s=0.9) == pytest.approx((0.6, 1.4))
    assert call_window([(4.9, 5.4)], CLIP) == pytest.approx((4.5, 5.0))
    assert call_window([(1.0, 1.2)], 0.3) == pytest.approx(
        (0.0, 0.3)
    )  # clip shorter than the minimum


@pytest.mark.parametrize("frame_rate", [12.5, 50.0, 86.13])
def test_call_frames_cover_the_window_at_every_frame_rate(frame_rate: float) -> None:
    n = round(CLIP * frame_rate)
    window = call_window([(2.4, 2.6)], CLIP)
    mask = select(n, CLIP, "call", window)
    times = frame_centres(n, CLIP)[mask]
    assert mask.sum() >= 6 or frame_rate < 13  # at 12.5 Hz, 0.5 s is 6 or 7 frames
    assert mask.sum() == pytest.approx(0.5 * frame_rate, abs=1)
    assert float(np.min(times)) >= 2.25 and float(np.max(times)) < 2.75


def test_very_coarse_frames_still_give_one_call_frame() -> None:
    mask = select(4, CLIP, "call", (2.6, 2.7))  # frames of 1.25 s, centres at 0.6, 1.9, 3.1, 4.4
    assert mask.tolist() == [False, False, True, False]
    assert not select(10, CLIP, "call", None).any()


def test_background_keeps_away_from_every_annotation() -> None:
    n = 250
    annotated = [(2.0, 3.0), (4.0, 4.3)]
    mask = select(n, CLIP, "background", None, annotated)
    times = frame_centres(n, CLIP)[mask]
    free = (times < 1.8) | ((times >= 3.2) & (times < 3.8)) | (times >= 4.5)
    assert free.all()
    assert (times < 1.8).any() and (times >= 4.5).any() and ((times >= 3.2) & (times < 3.8)).any()
    assert not select(n, CLIP, "background", None, [(0.3, 4.9)]).any()  # nothing far enough
    assert select(n, CLIP, "clip").all()
    with pytest.raises(ValueError, match="unknown mode"):
        select(n, CLIP, "other")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no frame"):
        frame_centres(0, CLIP)


def test_pool_separates_call_from_background() -> None:
    n = 250
    frames = np.zeros((n, 3))
    t = frame_centres(n, CLIP)
    frames[(t >= 2.0) & (t < 3.0), 0] = 1.0  # the call lights dimension 0
    frames[:, 1] = 5.0  # the background lights dimension 1 everywhere
    call = pool(frames, CLIP, "call", (2.0, 3.0), [(2.0, 3.0)])
    clip = pool(frames, CLIP, "clip")
    background = pool(frames, CLIP, "background", None, [(2.0, 3.0)])
    assert call is not None and clip is not None and background is not None
    assert call.tolist() == [1.0, 5.0, 0.0]
    assert clip[0] == pytest.approx(0.2)  # the call is diluted five times in the clip mean
    assert background.tolist() == [0.0, 5.0, 0.0]
    assert pool(frames, CLIP, "call", None) is None
    with pytest.raises(ValueError, match="frames, dimensions"):
        pool(np.zeros(10), CLIP, "clip")


def test_log_mel_frames_are_aligned_in_time_and_frequency() -> None:
    rate = 48000
    t = np.arange(int(CLIP * rate)) / rate
    x = 1e-3 * np.random.default_rng(0).standard_normal(t.size)
    burst = (t >= 2.0) & (t < 2.5)
    x[burst] += np.sin(2 * np.pi * 3000 * t[burst])
    frames = log_mel_frames(x, rate, 500.0, 12000.0)
    assert frames.shape[0] == 250 and 32 < frames.shape[1] <= 64
    loudest = np.max(frames, axis=1)
    on = frame_centres(250, CLIP)[loudest > float(np.max(loudest)) - 1.0]
    assert float(np.min(on)) == pytest.approx(2.0, abs=0.04)
    assert float(np.max(on)) == pytest.approx(2.5, abs=0.04)
    hum = 0.01 * np.sin(2 * np.pi * 100 * t)  # below the band, 20 dB above the noise
    quiet = log_mel_frames(x + hum, rate, 500.0, 12000.0)
    assert float(np.max(np.abs(quiet - frames)[10:-10])) < 0.05
    with pytest.raises(ValueError, match="shorter"):
        log_mel_frames(np.ones(100), rate, 500.0, 12000.0)
    short = log_mel_frames(x[:1500], rate, 500.0, 12000.0)
    assert short.shape[0] == 1
