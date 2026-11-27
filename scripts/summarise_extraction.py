"""Run record of an extraction, computed from its manifest(s).

Usage:
    uv run python scripts/summarise_extraction.py --run extract_eval_clips \
        --clips splits/eval_clips.csv --manifest path/to/manifest.csv \
        --extraction-commit <commit of the package that ran the extraction> \
        --out results/eval_extraction_summary.json

Several ``--manifest`` may be given when a list was extracted in shards.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bioacoustic_codec.fetch import sha256_file
from bioacoustic_codec.provenance import code_commit
from bioacoustic_codec.signal.quality import Limits


def summarise(manifests: list[Path], clips: Path) -> dict[str, Any]:
    m = pd.concat([pd.read_csv(p) for p in manifests], ignore_index=True)
    status = m["status"].astype(str).str.split(":").str[0]
    written = m[status.isin(["ok", "exists"])]
    lim = Limits()
    flags: dict[str, int] = {}
    if "source_seconds" in m:
        silent = m["source_silent"].astype(str).str.lower().eq("true")
        flags = {
            "silent": int(silent.sum()),
            "short": int((m["source_seconds"] < lim.min_seconds_ratio * m["duration_s"]).sum()),
            "saturated": int((m["source_saturated_fraction"] > lim.max_saturated_fraction).sum()),
            "dropout": int((m["source_longest_constant_run_s"] > lim.max_constant_run_s).sum()),
            "coarse": int((m["source_spread_in_steps"] < lim.min_spread_in_steps).sum()),
        }
    return {
        "clips_listed": len(m),
        "clips_written": len(written),
        "status": {str(k): int(v) for k, v in status.value_counts().items()},
        "bytes_fetched": int(pd.to_numeric(m["bytes_fetched"], errors="coerce").fillna(0).sum()),
        "clips_per_source_rate": {
            str(int(k)): int(v)
            for k, v in written["source_rate"].value_counts().sort_index().items()
        },
        "clips_per_split": {str(k): int(v) for k, v in written["split"].value_counts().items()},
        "integrity_flags": flags,
        "integrity_limits": vars(lim),
        "clip_list_sha256": sha256_file(clips),
        "manifest_sha256": [sha256_file(p) for p in manifests],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--extraction-commit", required=True)
    parser.add_argument("--target-rate", type=int, default=48000)
    parser.add_argument("--note", default="", help="how the extraction was run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    record = {
        "run": args.run,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": code_commit(),
        "extraction_commit": args.extraction_commit,
        "target_rate": args.target_rate,
        "bit_depth": 24,
        "note": args.note,
        **summarise(args.manifest, args.clips),
    }
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: record[k] for k in ("clips_listed", "clips_written", "status")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
