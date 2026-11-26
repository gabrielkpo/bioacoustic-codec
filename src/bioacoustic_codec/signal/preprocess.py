"""Preprocessing applied to every clip before any codec, encoder or metric.

Three steps, in this order: remove the constant offset, high-pass filter without time
shift, bring the clip to a reference level. The same settings are used for every site
and every system; stored audio stays raw and the chain is applied at load time, on the
48 kHz clip. Each system then receives that clip resampled to its own rate.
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
# One step of a 24-bit file. A clip whose level is below it holds no signal, only
# rounding noise, and must not be amplified.
SILENCE = 2.0**-23
FLOOR_PERCENTILE = 25.0


@dataclass(frozen=True)
class PreprocessConfig:
    """Settings of the chain. ``ident`` goes into every run record."""

    highpass_hz: float = 0.0  # 0 disables the filter
    order: int = 4  # per pass; the forward-backward filter has twice this order
    level: LevelMethod = "none"
    target_db: float = -25.0  # dB re full scale, of the reference level (unused by "peak")
    # The gain is reduced so that no sample exceeds the ceiling. 0.7 and not 1: resampling
    # the clip to another rate can raise its peak by up to about 20 %.
    peak_ceiling: float = 0.7

    @property
    def ident(self) -> str:
        fields = asdict(self)
        for name in ("highpass_hz", "target_db", "peak_ceiling"):
            fields[name] = float(fields[name])  # 500 and 500.0 are the same setting
        if self.level in ("peak", "none"):
            fields["target_db"] = None  # no effect on the output
        if self.level == "none":
            fields["peak_ceiling"] = None
        text = json.dumps(fields, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class PreprocessInfo:
    offset: float  # mean removed, in input units
    gain_db: float  # gain applied by the level step (0 when disabled or silent)
    limited: bool  # True when the peak ceiling reduced the gain
    silent: bool  # True when the clip holds no signal after filtering: returned as zeros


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
    the cut-off at each end (20 ms at 300 Hz), where the error can exceed the level of
    the filtered signal when the recording holds much more power below the cut-off than
    above it. Beyond that it is identical.
    """
    if cutoff_hz <= 0:
        return x
    if cutoff_hz >= rate / 2:
        raise ValueError(f"cut-off {cutoff_hz} Hz not below the Nyquist frequency {rate / 2} Hz")
    sos = butter(order, cutoff_hz, btype="highpass", fs=rate, output="sos")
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
    """Level the gain is computed from (linear amplitude); 0 for a clip without signal.

    ``rms``: RMS of the whole clip. ``floor``: 25th percentile of the RMS of the 50 ms
    frames that hold signal; it follows the background, ignores clicks and short events,
    and still follows the background when events fill up to three quarters of the clip
    or when part of the clip is empty. ``peak``: largest absolute sample.
    """
    if method == "rms":
        level = float(np.sqrt((x**2).mean()))
    elif method == "floor":
        frames = frame_rms(x, rate)
        live = frames[frames > SILENCE]
        level = float(np.percentile(live, FLOOR_PERCENTILE)) if live.size else 0.0
    elif method == "peak":
        level = float(np.max(np.abs(x)))
    else:
        raise ValueError(f"no reference level for method {method!r}")
    return level if level > SILENCE else 0.0


def level_gain(y: Array, rate: int, config: PreprocessConfig) -> tuple[float, bool, bool]:
    """Gain (linear) for an offset-free, filtered clip: ``(gain, limited, silent)``."""
    if config.level == "none":
        return 1.0, False, float(np.sqrt((y**2).mean())) <= SILENCE
    level = reference_level(y, rate, config.level)
    if level == 0.0:
        return 0.0, False, True
    allowed = config.peak_ceiling / float(np.max(np.abs(y)))
    if config.level == "peak":
        return allowed, False, False
    wanted = 10 ** (config.target_db / 20) / level
    return min(wanted, allowed), wanted > allowed, False


def preprocess(
    x: npt.ArrayLike, rate: int, config: PreprocessConfig
) -> tuple[Array, PreprocessInfo]:
    """Apply the chain to one clip. Returns the processed clip and what was done to it."""
    y, offset = remove_offset(x)
    y = high_pass(y, rate, config.highpass_hz, config.order)
    gain, limited, silent = level_gain(y, rate, config)
    if silent:
        return np.zeros_like(y), PreprocessInfo(offset, 0.0, False, True)
    return y * gain, PreprocessInfo(offset, float(20 * np.log10(gain)), limited, False)
