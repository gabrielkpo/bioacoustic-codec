"""From a sequence of frames to one vector per clip.

A clip is 5 s long and its call often lasts well under a second: where the frames are
averaged decides what a probe measures. Three summaries are used.

- ``call``: frames inside the annotated call the clip was built around (main measure);
- ``clip``: every frame (what a reader without the annotation gets);
- ``background``: frames away from any annotation (control: what can be predicted
  without the call).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

Window = tuple[float, float]
Mode = Literal["call", "clip", "background"]
Array = npt.NDArray[np.float64]

MIN_CALL_S = 0.5  # shorter calls get a window widened to this length
MARGIN_S = 0.2  # background frames stay this far from every annotation
MIN_BACKGROUND_S = 0.5


def call_window(
    events: Sequence[Window],
    clip_s: float,
    min_s: float = MIN_CALL_S,
    target_s: float | None = None,
) -> Window | None:
    """Window of the call a clip was built around, widened to ``min_s`` if shorter.

    Among the annotations of the clip's own label, the one whose centre is closest to
    ``target_s``, the time of the annotation the clip was built around. It defaults to
    the middle of the clip, which is wrong for a clip cut at the start of its file: pass
    it when known. A window shorter than ``min_s`` is widened symmetrically, then
    shifted to stay inside the clip. ``None`` without annotation.
    """
    if not events:
        return None
    target = clip_s / 2 if target_s is None else target_s
    begin, end = min(events, key=lambda w: abs((w[0] + w[1]) / 2 - target))
    begin, end = max(0.0, begin), min(clip_s, end)
    length = min(max(end - begin, min_s), clip_s)
    centre = (begin + end) / 2
    start = min(max(0.0, centre - length / 2), clip_s - length)
    return (start, start + length)


def frame_centres(n_frames: int, clip_s: float) -> Array:
    """Time of the centre of each frame, for frames that tile the clip evenly."""
    if n_frames < 1:
        raise ValueError("no frame")
    return (np.arange(n_frames) + 0.5) * clip_s / n_frames


def select(
    n_frames: int,
    clip_s: float,
    mode: Mode,
    call: Window | None = None,
    annotated: Sequence[Window] = (),
) -> npt.NDArray[np.bool_]:
    """Which frames a summary uses. An all-False mask means the summary does not exist."""
    t = frame_centres(n_frames, clip_s)
    if mode == "clip":
        return np.ones(n_frames, dtype=bool)
    if mode == "call":
        if call is None:
            return np.zeros(n_frames, dtype=bool)
        mask = (t >= call[0]) & (t < call[1])
        if not mask.any():  # frames longer than the window: take the one holding its centre
            mask[int(np.argmin(np.abs(t - (call[0] + call[1]) / 2)))] = True
        return np.asarray(mask, dtype=bool)
    if mode == "background":
        mask = np.ones(n_frames, dtype=bool)
        for begin, end in annotated:
            mask &= (t < begin - MARGIN_S) | (t >= end + MARGIN_S)
        if mask.sum() * clip_s / n_frames < MIN_BACKGROUND_S:
            return np.zeros(n_frames, dtype=bool)
        return np.asarray(mask, dtype=bool)
    raise ValueError(f"unknown mode {mode!r}")


def pool(
    frames: npt.ArrayLike,
    clip_s: float,
    mode: Mode,
    call: Window | None = None,
    annotated: Sequence[Window] = (),
) -> Array | None:
    """Mean of the selected frames of a ``(frames, dimensions)`` array, or ``None``."""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2:
        raise ValueError("frames must be a (frames, dimensions) array")
    mask = select(f.shape[0], clip_s, mode, call, annotated)
    if not mask.any():
        return None
    return np.asarray(f[mask].mean(axis=0), dtype=np.float64)


def longest_free_stretch(
    annotated: Sequence[Window],
    clip_s: float,
    margin_s: float = MARGIN_S,
    min_s: float = 1.0,
) -> Window | None:
    """Longest part of the clip at least ``margin_s`` away from every annotation.

    Used for the call-removed control: that stretch is encoded on its own, so that a
    model whose frames depend on the whole input cannot see the call. ``None`` when no
    stretch lasts ``min_s`` or more.
    """
    blocked = sorted((max(0.0, b - margin_s), min(clip_s, e + margin_s)) for b, e in annotated)
    best: Window | None = None
    cursor = 0.0
    for begin, end in [*blocked, (clip_s, clip_s)]:
        if begin - cursor >= min_s and (best is None or begin - cursor > best[1] - best[0]):
            best = (cursor, begin)
        cursor = max(cursor, end)
    return best
