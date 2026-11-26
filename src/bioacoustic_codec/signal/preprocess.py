"""Preprocessing applied to every clip before any codec, encoder or metric.

Three steps, in this order: remove the constant offset, high-pass filter without time
shift, bring the clip to a reference level. The same settings are used for every site
and every system; stored audio stays raw and the chain is applied at load time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, sosfiltfilt

Array = npt.NDArray[np.float64]
LevelMethod = Literal["rms", "floor", "peak", "none"]

FRAME_S = 0.05


@dataclass(frozen=True)
class PreprocessConfig:
    """Settings of the chain. ``ident`` goes into every run record."""

    highpass_hz: float = 0.0  # 0 disables the filter
    order: int = 4  # per pass; the forward-backward filter has twice this order
    level: LevelMethod = "none"
    target_db: float = -25.0  # dB re full scale: clip RMS (rms), median frame RMS (floor)
    peak_ceiling: float = 0.99  # the gain is reduced so that no sample exceeds this

    @property
    def ident(self) -> str:
        text = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class PreprocessInfo:
    offset: float  # mean removed, in input units
    gain_db: float  # gain applied by the level step (0 when disabled)
    limited: bool  # True when the peak ceiling reduced the gain
    silent: bool  # True when the clip had no energy after filtering: returned as zeros


def remove_offset(x: npt.ArrayLike) -> tuple[Array, float]:
    v = np.asarray(x, dtype=np.float64).ravel()
    if v.size == 0:
        raise ValueError("empty signal")
    if not np.isfinite(v).all():
        raise ValueError("non-finite samples")
    offset = float(v.mean())
    return v - offset, offset


def high_pass(x: Array, rate: int, cutoff_hz: float, order: int = 4) -> Array:
    """Zero-phase Butterworth high-pass (forward and backward), with mirrored edges.

    The clip is extended by its mirror image at both ends. A point-symmetric ("odd")
    extension would shift the local mean of an oscillating signal at each edge, and
    the filter would ring there. No extension can replace the missing context: compared
    with filtering the whole recording, the output differs over about six periods of
    the cut-off at each end (20 ms at 300 Hz) and is identical elsewhere.
    """
    if cutoff_hz <= 0:
        return x
    if cutoff_hz >= rate / 2:
        raise ValueError(f"cut-off {cutoff_hz} Hz not below the Nyquist frequency {rate / 2} Hz")
    sos = butter(order, cutoff_hz, btype="highpass", fs=rate, output="sos")
    # pad with about three periods of the cut-off so that the edges settle
    pad = min(x.size - 1, int(3 * rate / cutoff_hz))
    if pad < 1:
        raise ValueError("signal too short to filter")
    return np.asarray(sosfiltfilt(sos, x, padtype="even", padlen=pad), dtype=np.float64)


def frame_rms(x: Array, rate: int, frame_s: float = FRAME_S) -> Array:
    """RMS of consecutive frames (the incomplete last frame is dropped)."""
    n = max(1, int(frame_s * rate))
    frames = x[: x.size // n * n].reshape(-1, n)
    if frames.shape[0] == 0:
        frames = x.reshape(1, -1)
    return np.asarray(np.sqrt((frames**2).mean(axis=1)), dtype=np.float64)


def reference_level(x: Array, rate: int, method: LevelMethod) -> float:
    """Level the gain is computed from (linear amplitude); 0 for a silent clip.

    ``rms``: RMS of the whole clip. ``floor``: median of the 50 ms frame RMS, which
    follows the background and ignores short events and clicks. ``peak``: largest
    absolute sample.
    """
    if method == "rms":
        return float(np.sqrt((x**2).mean()))
    if method == "floor":
        return float(np.median(frame_rms(x, rate)))
    if method == "peak":
        return float(np.abs(x).max())
    raise ValueError(f"no reference level for method {method!r}")


def preprocess(
    x: npt.ArrayLike, rate: int, config: PreprocessConfig
) -> tuple[Array, PreprocessInfo]:
    """Apply the chain to one clip. Returns the processed clip and what was done to it."""
    y, offset = remove_offset(x)
    y = high_pass(y, rate, config.highpass_hz, config.order)
    if config.level == "none":
        return y, PreprocessInfo(offset, 0.0, False, not bool(np.any(y)))
    level = reference_level(y, rate, config.level)
    peak = float(np.abs(y).max())
    if level <= 0.0 or peak <= 0.0:
        return np.zeros_like(y), PreprocessInfo(offset, 0.0, False, True)
    target = 1.0 if config.level == "peak" else 10 ** (config.target_db / 20)
    wanted = min(target, config.peak_ceiling) / level if config.level == "peak" else target / level
    gain = min(wanted, config.peak_ceiling / peak)
    info = PreprocessInfo(offset, float(20 * np.log10(gain)), gain < wanted, False)
    return y * gain, info
