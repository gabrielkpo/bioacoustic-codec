"""Check the versioned split files and run records.

Usage: uv run python scripts/check_repo_data.py

- every evaluation site (``Dataset``) belongs to exactly one split, and the
  training segments come only from train sites;
- the clip lists match the SHA-256 written in the extraction records;
- every run record is a JSON object with a ``run`` name and a ``code_commit``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from bioacoustic_codec.fetch import sha256_file

ROOT = Path(__file__).resolve().parent.parent


def problems(root: Path = ROOT) -> list[str]:
    found: list[str] = []
    clips = pd.read_csv(root / "splits/eval_clips.csv")
    per_site = clips.groupby("Dataset")["split"].nunique()
    found += [f"site {s} is in several splits" for s in per_site[per_site > 1].index]
    train_sites = set(clips.loc[clips["split"] == "train", "Dataset"])
    segments = pd.read_csv(root / "splits/train_segments.csv.gz")
    if set(segments["split"]) != {"train"}:
        found.append("training segments hold a split other than train")
    outside = set(segments["Dataset"]) - train_sites - set(per_site.index)
    leaked = set(segments["Dataset"]) & set(clips.loc[clips["split"] != "train", "Dataset"])
    found += [f"training segments use val/test site {s}" for s in sorted(leaked)]
    found += [f"training segments use unknown site {s}" for s in sorted(outside)]
    for record, listed in (
        ("eval_extraction_summary.json", "splits/eval_clips.csv"),
        ("train_extraction_summary.json", "splits/train_segments.csv.gz"),
    ):
        expected = json.loads((root / "results" / record).read_text()).get("clip_list_sha256")
        if expected != sha256_file(root / listed):
            found.append(f"{listed} does not match the SHA-256 in results/{record}")
    for path in sorted((root / "results").glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            found.append(f"{path.name}: not JSON ({exc})")
            continue
        if not isinstance(data, dict) or not data.get("run") or not data.get("code_commit"):
            found.append(f"{path.name}: no run name or code_commit")
    return found


def main() -> int:
    found = problems()
    for p in found:
        print(p)
    print("ok" if not found else f"{len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
