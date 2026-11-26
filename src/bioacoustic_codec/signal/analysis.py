"""Signal descriptors used to look at the recordings before any model: spectrum,
power per band, share of low-frequency power, and signal-to-noise ratio of an
annotated event against the rest of its clip.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import welch

Array = npt.NDArray[np.float64]
Band = tuple[float, float]
Window = tuple[float, float]


def power_spectrum(x: npt.ArrayLike, rate: int, nperseg: int = 4096) -> tuple[Array, Array]:
    """Welch power spectral density (linear units per Hz) of the mean-removed signal."""
    v = np.asarray(x, dtype=np.float64).ravel()
    if v.size < 16:
        raise ValueError("signal too short")
    f, p = welch(v - v.mean(), fs=rate, nperseg=min(nperseg, v.size))
    return np.asarray(f, dtype=np.float64), np.asarray(p, dtype=np.float64)


def band_power(x: npt.ArrayLike, rate: int, band: Band, nperseg: int = 4096) -> float:
    """Mean power of the signal between the band edges (Hz)."""
    low, high = band
    if not 0 <= low < high <= rate / 2:
        raise ValueError(f"band {band} outside 0..{rate / 2} Hz")
    f, p = power_spectrum(x, rate, nperseg)
    keep = (f >= low) & (f <= high)
    if keep.sum() < 2:
        raise ValueError("band narrower than the frequency resolution")
    return float(np.sum(p[keep]) * (f[1] - f[0]))


def low_frequency_share(x: npt.ArrayLike, rate: int, cutoff: float) -> float:
    """Share of the (mean-removed) power that lies below ``cutoff`` Hz, between 0 and 1."""
    total = band_power(x, rate, (0.0, rate / 2))
    if total == 0.0:
        raise ValueError("silent signal")
    return band_power(x, rate, (0.0, cutoff)) / total


def dc_offset(x: npt.ArrayLike) -> float:
    """Mean of the signal divided by its standard deviation (0 for a centred signal)."""
    v = np.asarray(x, dtype=np.float64).ravel()
    spread = float(v.std())
    if spread == 0.0:
        raise ValueError("constant signal")
    return float(v.mean()) / spread


def event_windows(
    annotations: pd.DataFrame, obj: str, clip_start: float, clip_s: float
) -> list[Window]:
    """Annotated intervals of file ``obj`` that fall in the clip, in clip time (seconds)."""
    a = annotations[annotations["Object"] == obj]
    begin = a["FileBeginSec"].to_numpy(dtype=float) - clip_start
    end = a["FileEndSec"].to_numpy(dtype=float) - clip_start
    inside = (end > 0) & (begin < clip_s)
    pairs = zip(begin[inside], end[inside], strict=True)
    return sorted((max(0.0, float(b)), min(clip_s, float(e))) for b, e in pairs)


def split_event_background(
    x: npt.ArrayLike, rate: int, windows: Sequence[Window], margin_s: float = 0.2
) -> tuple[Array, Array]:
    """Samples inside the windows, and samples farther than ``margin_s`` from every window."""
    v = np.asarray(x, dtype=np.float64).ravel()
    t = np.arange(v.size) / rate
    event = np.zeros(v.size, dtype=bool)
    near = np.zeros(v.size, dtype=bool)
    for begin, end in windows:
        event |= (t >= begin) & (t < end)
        near |= (t >= begin - margin_s) & (t < end + margin_s)
    return v[event], v[~near]


def snr_db(
    x: npt.ArrayLike,
    rate: int,
    windows: Sequence[Window],
    band: Band,
    min_s: float = 0.2,
) -> float | None:
    """Signal-to-noise ratio of the annotated events in a band, in dB.

    Power during the events is compared with the power of the rest of the clip; the
    background power is subtracted from the event power. ``None`` when the events or
    the background last less than ``min_s`` seconds, and ``-inf`` when the events are
    not louder than the background.
    """
    event, background = split_event_background(x, rate, windows)
    if min(event.size, background.size) < min_s * rate:
        return None
    noise = band_power(background, rate, band, nperseg=1024)
    if noise == 0.0:
        return None
    excess = band_power(event, rate, band, nperseg=1024) - noise
    if excess <= 0.0:
        return float("-inf")
    return float(10 * np.log10(excess / noise))
