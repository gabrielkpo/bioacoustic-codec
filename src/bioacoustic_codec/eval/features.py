"""Log-mel frames: the reference representation without any learnt model."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.signal import stft

from bioacoustic_codec.eval.metrics import mel_filterbank

Array = npt.NDArray[np.float64]


def log_mel_frames(
    x: npt.ArrayLike,
    rate: int,
    low_hz: float,
    high_hz: float,
    n_mels: int = 64,
    frame_rate: float = 50.0,
    window: int = 2048,
    floor: float = 1e-10,
) -> Array:
    """``(frames, n_mels)`` log10 mel power in a band, at ``frame_rate`` frames per second.

    The clip is padded at both ends so that frames tile it evenly: frame ``i`` is
    centred on ``(i + 0.5) / frame_rate`` seconds. Filters too narrow to hold a
    frequency bin are dropped, so the number of columns can be below ``n_mels``.
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    hop = round(rate / frame_rate)
    if v.size < hop:
        raise ValueError("signal shorter than one frame")
    n_frames = v.size // hop
    padded = np.pad(
        v, (window // 2 - hop // 2, window), mode="reflect" if v.size > window else "edge"
    )
    _, _, spec = stft(
        padded, fs=rate, nperseg=window, noverlap=window - hop, boundary=None, padded=False
    )
    power = np.abs(spec[:, :n_frames]) ** 2
    bank = mel_filterbank(window, rate, n_mels, (low_hz, high_hz))
    bank = bank[bank.sum(axis=1) > 0]
    return np.asarray(np.log10(bank @ power + floor).T, dtype=np.float64)
