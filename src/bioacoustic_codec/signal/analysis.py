"""Signal descriptors used to look at the recordings before any model: spectrum,
power per band, share of low-frequency power, and signal-to-noise ratio of an
annotated event against the rest of its clip.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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


def adjacent_background(
    event: Window, annotated: Sequence[Window], clip_s: float, gap_s: float = 0.1
) -> list[Window]:
    """Windows as long as the event, just before and just after it, free of any annotation.

    Background taken next to the event, and for the same duration, keeps slow changes
    of the noise from being counted as part of the event.
    """
    begin, end = event
    length = end - begin
    candidates = [(begin - gap_s - length, begin - gap_s), (end + gap_s, end + gap_s + length)]
    free = []
    for a, b in candidates:
        inside = a >= 0.0 and b <= clip_s
        if inside and all(b <= other[0] or a >= other[1] for other in annotated):
            free.append((a, b))
    return free


def band_powers(
    x: npt.ArrayLike, rate: int, window: Window, edges: npt.ArrayLike, nperseg: int = 4096
) -> Array:
    """Power of one contiguous window of the clip in each band ``[edges[i], edges[i+1])``."""
    v = np.asarray(x, dtype=np.float64).ravel()
    e = np.asarray(edges, dtype=np.float64)
    segment = v[int(window[0] * rate) : int(window[1] * rate)]
    if segment.size < nperseg:
        raise ValueError("window shorter than one analysis segment")
    f, p = welch(segment - segment.mean(), fs=rate, nperseg=nperseg)
    index = np.searchsorted(e, f, side="right") - 1
    keep = (index >= 0) & (index < e.size - 1)
    sums = np.bincount(index[keep], weights=p[keep], minlength=e.size - 1)
    return np.asarray(sums * (f[1] - f[0]), dtype=np.float64)


def event_gain_db(
    x: npt.ArrayLike,
    rate: int,
    events: Sequence[Window],
    annotated: Sequence[Window],
    edges: npt.ArrayLike,
    nperseg: int = 4096,
) -> list[Array]:
    """For each event, the level of each band during the event relative to just around it, in dB.

    One vector per event: ``10 log10(event power / adjacent background power)`` per band.
    A ratio per band, and not a difference of powers: the low-frequency noise of these
    recordings is tens of dB above the calls and drifts within a clip, so a difference
    of powers is dominated by that drift and cannot be averaged out, whereas the ratio
    scatters symmetrically around 0 dB in every band where the event adds nothing.
    Events shorter than one analysis segment, or without free background next to them,
    are skipped; a band without background power is NaN.
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    e = np.asarray(edges, dtype=np.float64)
    clip_s = v.size / rate
    out = []
    for event in events:
        if (event[1] - event[0]) * rate < nperseg:
            continue
        neighbours = adjacent_background(event, annotated, clip_s)
        if not neighbours:
            continue
        background = np.mean([band_powers(v, rate, w, e, nperseg) for w in neighbours], axis=0)
        during = band_powers(v, rate, event, e, nperseg)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = 10 * np.log10(during / background)
        out.append(np.where((background > 0) & (during > 0), gain, np.nan))
    return out


@dataclass(frozen=True)
class BandEvidence:
    """Per band: typical gain of events over their background, and whether it is established."""

    median_db: Array
    low_db: Array  # lower bound of the bootstrap interval of the median
    high_db: Array
    units: npt.NDArray[np.intp]  # units with a value in the band
    carries_events: npt.NDArray[np.bool_]


def band_evidence(
    gains: npt.ArrayLike,
    min_db: float = 1.0,
    confidence: float = 0.99,
    resamples: int = 2000,
    min_units: int = 10,
    seed: int = 0,
) -> BandEvidence:
    """Which bands events demonstrably add energy to.

    ``gains`` holds one vector per unit (a recording file). A band carries event energy
    when the median gain over units is at least ``min_db`` and the lower bound of its
    bootstrap interval is above 0 dB. The interval resamples units.
    """
    g = np.atleast_2d(np.asarray(gains, dtype=np.float64))
    rng = np.random.default_rng(seed)
    count = np.sum(~np.isnan(g), axis=0)
    enough = count >= min_units
    median = np.full(g.shape[1], np.nan)
    low, high = median.copy(), median.copy()
    if enough.any():
        used = g[:, enough]
        with np.errstate(all="ignore"):
            median[enough] = np.nanmedian(used, axis=0)
            draws = np.array(
                [
                    np.nanmedian(used[rng.integers(0, len(used), size=len(used))], axis=0)
                    for _ in range(resamples)
                ]
            )
            tail = (1 - confidence) / 2 * 100
            low[enough], high[enough] = np.nanpercentile(draws, [tail, 100 - tail], axis=0)
    carries = enough & (np.nan_to_num(median, nan=-np.inf) >= min_db) & (np.nan_to_num(low) > 0)
    return BandEvidence(median, low, high, np.asarray(count, dtype=np.intp), carries)


def highest_cutoff_below_events(
    carries_events: npt.ArrayLike, edges: npt.ArrayLike, candidates: Sequence[float]
) -> float | None:
    """Highest candidate cut-off with no event-carrying band starting below it.

    ``None`` when even the lowest candidate would cut into a band that carries events.
    Candidates must be band edges.
    """
    e = np.asarray(edges, dtype=np.float64)
    carries = np.asarray(carries_events, dtype=bool)
    best = None
    for c in sorted(candidates):
        if not np.isclose(e, c).any():
            raise ValueError(f"{c} Hz is not a band edge")
        if carries[e[:-1] < c - 1e-9].any():
            break
        best = c
    return best
