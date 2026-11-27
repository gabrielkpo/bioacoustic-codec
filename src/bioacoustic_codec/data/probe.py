"""Measure partial reads on a sample of annotated calls, one batch per provider.

Usage: python -m bioacoustic_codec.data.probe --annotations data/Annotations.csv \
    --out results/data_access_probe.json
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from bioacoustic_codec.data.annotations import (
    attach_objects,
    index_audio_objects,
    load_annotations,
    summarize,
)
from bioacoustic_codec.data.audio import read_segment
from bioacoustic_codec.data.extract import READ_ERRORS
from bioacoustic_codec.data.remote import list_objects


def _commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-provider", type=int, default=3)
    parser.add_argument("--clip-s", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    df = attach_objects(load_annotations(args.annotations), index_audio_objects(list_objects()))
    summary = summarize(df)
    rng = np.random.default_rng(args.seed)
    rows = []
    for provider, group in df.dropna(subset=["Object"]).groupby("Provider"):
        files = group.drop_duplicates("Object")
        take = files.iloc[rng.permutation(len(files))[: args.per_provider]]
        for _, ann in take.iterrows():
            centre = (ann["FileBeginSec"] + ann["FileEndSec"]) / 2
            start = max(0.0, centre - args.clip_s / 2)
            t0 = time.perf_counter()
            try:
                samples, rate, fetched = read_segment(
                    str(ann["Object"]), int(ann["ObjectSize"]), start, args.clip_s
                )
                error = None
            except READ_ERRORS as exc:
                samples, rate, fetched, error = np.zeros(0, np.float32), 0, 0, repr(exc)
            rows.append(
                {
                    "provider": provider,
                    "object": ann["Object"],
                    "object_bytes": int(ann["ObjectSize"]),
                    "sample_rate": rate,
                    "seconds_read": round(len(samples) / rate, 3) if rate else 0.0,
                    "bytes_fetched": fetched,
                    "wall_s": round(time.perf_counter() - t0, 3),
                    "error": error,
                }
            )
    ok = [r for r in rows if r["error"] is None]
    record = {
        "run": "data_access_probe",
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": _commit(),
        "python": platform.python_version(),
        "seed": args.seed,
        "clip_s": args.clip_s,
        "corpus_summary": summary,
        "reads": rows,
        "reads_ok": len(ok),
        "reads_failed": len(rows) - len(ok),
        "median_wall_s": float(np.median([r["wall_s"] for r in ok])) if ok else None,
        "median_bytes_fetched": float(np.median([r["bytes_fetched"] for r in ok])) if ok else None,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(json.dumps({k: record[k] for k in ("reads_ok", "reads_failed", "median_wall_s")}))
    return 0 if len(ok) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
