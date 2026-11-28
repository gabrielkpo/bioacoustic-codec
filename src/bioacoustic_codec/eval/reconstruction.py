"""Reconstruction scores as the protocol defines them.

Both signals get the same high-pass filter before scoring, and bands start at the
cut-off: below it the reference is empty by construction, and noise a codec adds there
must not enter the score.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy.typing as npt

from bioacoustic_codec.eval.metrics import Band, align, mel_distance, si_sdr
from bioacoustic_codec.signal.preprocess import PreprocessConfig, preprocess


def reconstruction_scores(
    reference: npt.ArrayLike,
    estimate: npt.ArrayLike,
    rate: int,
    cutoff_hz: float,
    bands: Mapping[str, Band],
) -> dict[str, float]:
    """``{"mel/<band>": ..., "si_sdr/<band>": ...}`` for each named band.

    A band whose lower edge is below the cut-off starts at the cut-off. The signals are
    cut to the same length first (codecs pad or trim).
    """
    ref, est = align(reference, estimate)
    again = PreprocessConfig(highpass_hz=cutoff_hz)
    ref, _ = preprocess(ref, rate, again)
    est, _ = preprocess(est, rate, again)
    out = {}
    for name, (low, high) in bands.items():
        band = (max(low, cutoff_hz), min(high, rate / 2))
        out[f"mel/{name}"] = mel_distance(ref, est, rate, band=band)
        out[f"si_sdr/{name}"] = si_sdr(ref, est, rate, band=band)
    return out
