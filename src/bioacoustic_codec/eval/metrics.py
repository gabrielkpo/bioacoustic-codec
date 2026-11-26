"""Reconstruction metrics: SI-SDR and multi-scale log-mel distance, optionally band-limited.

Signals are mono float arrays at the same sample rate. A band is a ``(low_hz, high_hz)``
pair; the mel distance restricts its filterbank to the band and SI-SDR band-passes both
signals first.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, get_window, sosfiltfilt, stft

Array = npt.NDArray[np.float64]
Band = tuple[float, float]

WINDOWS = (256, 512, 1024, 2048)
EPS = 1e-5


def align(ref: npt.ArrayLike, est: npt.ArrayLike) -> tuple[Array, Array]:
    """Both signals as float64, cut to the shorter length (codecs may pad or trim)."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    e = np.asarray(est, dtype=np.float64).ravel()
    n = min(r.size, e.size)
    if n == 0:
        raise ValueError("empty signal")
    return r[:n], e[:n]


def band_pass(x: Array, rate: int, band: Band) -> Array:
    low, high = band
    nyquist = rate / 2
    if not 0 <= low < high <= nyquist:
        raise ValueError(f"band {band} outside 0..{nyquist} Hz")
    if low == 0 and high == nyquist:
        return x
    if low == 0:
        sos = butter(8, high, btype="lowpass", fs=rate, output="sos")
    elif high == nyquist:
        sos = butter(8, low, btype="highpass", fs=rate, output="sos")
    else:
        sos = butter(8, (low, high), btype="bandpass", fs=rate, output="sos")
    return np.asarray(sosfiltfilt(sos, x), dtype=np.float64)


def si_sdr(
    ref: npt.ArrayLike, est: npt.ArrayLike, rate: int = 0, band: Band | None = None
) -> float:
    """Scale-invariant signal-to-distortion ratio in dB (higher is better)."""
    r, e = align(ref, est)
    if band is not None:
        r, e = band_pass(r, rate, band), band_pass(e, rate, band)
    r = r - r.mean()
    e = e - e.mean()
    energy = float(r @ r)
    if energy == 0.0:
        raise ValueError("reference is silent")
    target = (float(e @ r) / energy) * r
    noise = e - target
    num = float(target @ target)
    den = float(noise @ noise)
    if num == 0.0:
        return float("-inf")
    if den == 0.0:
        return float("inf")
    return float(10 * np.log10(num / den))


def _hz_to_mel(f: Array) -> Array:
    return np.asarray(2595.0 * np.log10(1.0 + f / 700.0), dtype=np.float64)


def _mel_to_hz(m: Array) -> Array:
    return np.asarray(700.0 * (10.0 ** (m / 2595.0) - 1.0), dtype=np.float64)


def mel_filterbank(n_fft: int, rate: int, n_mels: int, band: Band) -> Array:
    """Triangular filters (HTK mel scale) between the band edges: ``(n_mels, n_fft // 2 + 1)``."""
    low, high = band
    if not 0 <= low < high <= rate / 2:
        raise ValueError(f"band {band} outside 0..{rate / 2} Hz")
    freqs = np.linspace(0.0, rate / 2, n_fft // 2 + 1)
    edges = _mel_to_hz(
        np.linspace(_hz_to_mel(np.array(low)), _hz_to_mel(np.array(high)), n_mels + 2)
    )
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs[None, :] - lower) / (centre - lower)
    down = (upper - freqs[None, :]) / (upper - centre)
    return np.asarray(np.clip(np.minimum(up, down), 0.0, None), dtype=np.float64)


def _log_mel(x: Array, rate: int, window: int, n_mels: int, band: Band) -> Array:
    _, _, spec = stft(x, fs=rate, nperseg=window, noverlap=window - window // 4, padded=False)
    # scipy divides by the window sum; undo it so that EPS is a floor for quiet signals
    # and not a ceiling. Filters too narrow to hold an FFT bin are dropped.
    magnitude = np.abs(spec) * float(get_window("hann", window).sum())
    bank = mel_filterbank(window, rate, n_mels, band)
    bank = bank[bank.sum(axis=1) > 0]
    return np.asarray(np.log10(bank @ magnitude + EPS), dtype=np.float64)


def mel_distance(
    ref: npt.ArrayLike,
    est: npt.ArrayLike,
    rate: int,
    band: Band | None = None,
    n_mels: int = 64,
    windows: tuple[int, ...] = WINDOWS,
) -> float:
    """Mean absolute log-mel difference over several window sizes (lower is better, 0 if equal)."""
    r, e = align(ref, est)
    b = band if band is not None else (0.0, rate / 2)
    usable = [w for w in windows if w <= r.size]
    if not usable:
        raise ValueError("signal shorter than the smallest window")
    diffs = [
        float(np.abs(_log_mel(r, rate, w, n_mels, b) - _log_mel(e, rate, w, n_mels, b)).mean())
        for w in usable
    ]
    return float(np.mean(diffs))
