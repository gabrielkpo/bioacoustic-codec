"""Integrity checks on a clip: saturation, dropouts, resolution, duplicates.

They look at the samples only, not at what the clip contains. Saturation, dropouts and
resolution must be measured on the samples as recorded: resampling spreads a held or
saturated value over neighbouring samples and fills the quantisation grid, after which
none of the three can be seen. The extraction therefore runs them on the source
samples and writes the results to its manifest.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def _runs(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.intp]:
    """Lengths of the runs of consecutive True values."""
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return np.asarray(edges[1::2] - edges[::2], dtype=np.intp)


def saturated_fraction(x: Array, min_count: int = 3, min_levels: int = 16) -> float:
    """Share of samples sitting exactly on one of the clip's two extreme values.

    A saturated recorder writes its rail value again and again; a clean signal reaches
    its maximum and its minimum once or twice. Each rail is counted at its own extreme,
    because PCM rails are asymmetric (+32767 and -32768 in 16 bits). Fewer than
    ``min_count`` samples on a rail count as zero, and so does a constant clip. A clip
    with fewer than ``min_levels`` distinct values is too coarse to tell (its extremes
    are reached often without any saturation) and counts as zero; the resolution check
    reports it.
    """
    if x.size == 0:
        raise ValueError("empty signal")
    if float(x.std()) == 0.0 or np.unique(x).size < min_levels:
        return 0.0
    total = 0
    for rail in (float(np.max(x)), float(np.min(x))):
        count = int(np.count_nonzero(x == rail))
        total += count if count >= min_count else 0
    return total / x.size


def longest_constant_run_s(x: Array, rate: int) -> float:
    """Duration of the longest stretch of identical consecutive samples (a dropout)."""
    if x.size == 0:
        raise ValueError("empty signal")
    if x.size == 1:
        return 1 / rate
    runs = _runs(np.diff(x) == 0)
    return float((int(np.max(runs)) + 1) / rate) if runs.size else 1 / rate


def spread_in_steps(x: Array) -> float:
    """Standard deviation divided by the quantisation step actually used by the clip.

    The step is the smallest gap between two distinct sample values. A few steps mean
    that the recording uses only the bottom of its number range: its quantisation noise
    is then comparable to the signal. Infinite for a constant clip has no meaning: 0.
    """
    values = np.unique(x)
    if values.size < 2:
        return 0.0
    step = float(np.min(np.diff(values)))
    return float(x.std() / step)


def content_hash(x: Array) -> str:
    """Hash of the samples rounded to 24 bits, to find clips with identical audio."""
    ints = np.round(np.clip(x, -1.0, 1.0) * (2**23 - 1)).astype("<i4")
    return hashlib.sha1(ints.tobytes(), usedforsecurity=False).hexdigest()[:16]


@dataclass(frozen=True)
class Quality:
    seconds: float
    offset_over_spread: float  # |mean| / standard deviation
    saturated_fraction: float
    longest_constant_run_s: float
    spread_in_steps: float
    silent: bool
    content_hash: str


def assess(x: npt.ArrayLike, rate: int) -> Quality:
    v = np.asarray(x, dtype=np.float64).ravel()
    if v.size == 0:
        raise ValueError("empty signal")
    spread = float(v.std())
    return Quality(
        seconds=v.size / rate,
        offset_over_spread=abs(float(v.mean())) / spread if spread > 0 else 0.0,
        saturated_fraction=saturated_fraction(v),
        longest_constant_run_s=longest_constant_run_s(v, rate),
        spread_in_steps=spread_in_steps(v),
        silent=spread == 0.0,
        content_hash=content_hash(v),
    )


@dataclass(frozen=True)
class Limits:
    """Thresholds beyond which a clip is flagged."""

    min_seconds_ratio: float = 0.98  # of the expected duration
    max_saturated_fraction: float = 0.001
    max_constant_run_s: float = 0.05
    min_spread_in_steps: float = 4.0


def flags(q: Quality, expected_s: float, limits: Limits | None = None) -> list[str]:
    """Names of the checks the clip fails (empty when it passes them all)."""
    lim = limits or Limits()
    out = []
    if q.silent:
        out.append("silent")
    if q.seconds < lim.min_seconds_ratio * expected_s:
        out.append("short")
    if q.saturated_fraction > lim.max_saturated_fraction:
        out.append("saturated")
    if not q.silent and q.longest_constant_run_s > lim.max_constant_run_s:
        out.append("dropout")
    if not q.silent and q.spread_in_steps < lim.min_spread_in_steps:
        out.append("coarse")
    return out


def as_record(q: Quality) -> dict[str, Any]:
    return asdict(q)
