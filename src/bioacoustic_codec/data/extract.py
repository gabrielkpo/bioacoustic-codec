"""Extract listed clips from the bucket, resample them and write FLAC files.

Usage: python -m bioacoustic_codec.data.extract --clips splits/eval_clips.csv \
    --out /path/to/clips --sample-rate 48000 [--limit 100]

Resumable: clips already written are skipped. A manifest CSV lists every clip with
its status, original sample rate and output path.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from bioacoustic_codec.data.audio import read_segment
from bioacoustic_codec.signal.quality import assess

# What a ranged read of a remote recording can raise: network and TLS errors (OSError,
# including URLError), a truncated HTTP body, a file libsndfile cannot decode, or a WAV
# header that does not parse. A failed clip is recorded in the manifest; any other
# exception is a bug and stops the run.
READ_ERRORS = (OSError, http.client.HTTPException, RuntimeError, ValueError)

Reader = Callable[[str, int, float, float], tuple[npt.NDArray[np.float32], int, int]]

# Integrity measures taken on the source samples, before resampling hides them.
SOURCE_CHECKS = (
    "source_seconds",
    "source_offset_over_spread",
    "source_saturated_fraction",
    "source_longest_constant_run_s",
    "source_spread_in_steps",
    "source_silent",
)
CARRIED = ("source_rate", "bytes_fetched", *SOURCE_CHECKS)


def source_checks(x: npt.NDArray[np.float32], rate: int) -> dict[str, Any]:
    if x.size == 0:
        return dict.fromkeys(SOURCE_CHECKS) | {"source_seconds": 0.0, "source_silent": True}
    q = assess(x, rate)
    return {
        "source_seconds": q.seconds,
        "source_offset_over_spread": q.offset_over_spread,
        "source_saturated_fraction": q.saturated_fraction,
        "source_longest_constant_run_s": q.longest_constant_run_s,
        "source_spread_in_steps": q.spread_in_steps,
        "source_silent": q.silent,
    }


def resample(x: npt.NDArray[np.float32], rate: int, target: int) -> npt.NDArray[np.float32]:
    """Polyphase resampling to ``target`` Hz (anti-aliased when downsampling)."""
    if rate == target or x.size == 0:
        return x.astype(np.float32)
    ratio = Fraction(target, rate).limit_denominator(1000)
    y = resample_poly(x, ratio.numerator, ratio.denominator)
    return np.asarray(y, dtype=np.float32)


def clip_id(obj: str, start_s: float, duration_s: float) -> str:
    key = f"{obj}|{start_s:.3f}|{duration_s:.3f}"
    return hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:16]


def extract_one(row: dict[str, Any], out: Path, target: int, reader: Reader) -> dict[str, Any]:
    cid = clip_id(str(row["Object"]), float(row["start_s"]), float(row["duration_s"]))
    path = out / str(row.get("split", "all")) / f"{cid}.flac"
    empty = dict.fromkeys(SOURCE_CHECKS)
    base = {"clip_id": cid, "path": str(path.relative_to(out))}
    if path.exists():
        return {**base, "status": "exists", "source_rate": None, "bytes_fetched": 0, **empty}
    try:
        x, rate, fetched = reader(
            str(row["Object"]),
            int(row["ObjectSize"]),
            float(row["start_s"]),
            float(row["duration_s"]),
        )
        checks = source_checks(x, rate)
        if x.size == 0:  # the clip starts past the end of its file: nothing to write
            empty_read = {"status": "empty", "source_rate": rate, "bytes_fetched": fetched}
            return {**base, **empty_read, **checks}
        y = resample(x, rate, target)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        # 24 bits: some sources are 24-bit and so quiet that 16 bits keep only a few steps
        sf.write(tmp, np.clip(y, -1.0, 1.0), target, format="FLAC", subtype="PCM_24")
        tmp.replace(path)
        done = {"status": "ok", "source_rate": rate, "bytes_fetched": fetched}
        return {**base, **done, **checks}
    except READ_ERRORS as exc:
        failed = {"status": f"error: {exc!r}", "source_rate": None, "bytes_fetched": 0}
        return {**base, **failed, **empty}


def extract(
    clips: pd.DataFrame,
    out: Path,
    target: int,
    workers: int = 8,
    reader: Reader = read_segment,
) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    rows = clips.to_dict("records")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda r: extract_one(r, out, target, reader), rows))
    manifest = pd.concat([clips.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    previous_path = out / "manifest.csv"
    if previous_path.exists():
        previous = pd.read_csv(previous_path).set_index("clip_id")
        known = manifest["clip_id"].isin(previous.index) & (manifest["status"] == "exists")
        for col in CARRIED:
            if col in previous.columns:
                kept = previous.loc[manifest.loc[known, "clip_id"], col].to_numpy()
                manifest[col] = manifest[col].astype(object)
                manifest.loc[known, col] = kept
    manifest.to_csv(previous_path, index=False)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit", type=int, default=0, help="at most N clips, the same number per label (0: all)"
    )
    args = parser.parse_args(argv)
    clips = pd.read_csv(args.clips)
    if args.limit:
        # spread the sample over the labels of an evaluation list, or the kinds of a
        # training segment list
        group = "label" if "label" in clips else "kind" if "kind" in clips else None
        if group is not None:
            per_group = max(1, args.limit // clips[group].nunique())
            clips = clips.groupby(group, group_keys=False).head(per_group)
        clips = clips.head(args.limit)
    manifest = extract(clips, args.out, args.sample_rate, args.workers, reader=read_segment)
    status = manifest["status"].str.split(":").str[0].value_counts().to_dict()
    print(status)
    return 0 if all(s in ("ok", "exists", "empty") for s in status) else 1


if __name__ == "__main__":
    raise SystemExit(main())
