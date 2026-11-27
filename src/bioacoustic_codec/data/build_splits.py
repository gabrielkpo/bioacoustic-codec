"""Build the site split and the evaluation clip list.

Usage: python -m bioacoustic_codec.data.build_splits --annotations data/Annotations.csv
Writes splits/sites.json, splits/eval_clips.csv and results/splits_summary.json.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from bioacoustic_codec.data.annotations import attach_objects, index_audio_objects, load_annotations
from bioacoustic_codec.data.remote import list_objects
from bioacoustic_codec.data.splits import SplitTargets, eval_clips, label_column, search_site_split
from bioacoustic_codec.provenance import code_commit


def build(
    annotations: Path,
    out_dir: Path,
    results_dir: Path,
    objects: Iterable[dict[str, Any]],
    targets: SplitTargets,
    cap: int,
) -> dict[str, Any]:
    df = attach_objects(load_annotations(annotations), index_audio_objects(objects))
    df["label"] = label_column(df)
    counts = pd.crosstab(df["Dataset"], df["label"])
    assign = search_site_split(counts, targets)
    clips = eval_clips(df, assign, cap_per_label_site=cap, seed=targets.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sites.json").write_text(json.dumps(dict(sorted(assign.items())), indent=2) + "\n")
    clips.to_csv(out_dir / "eval_clips.csv", index=False, float_format="%.3f")
    split = pd.Series(assign)
    summary = {
        "run": "build_splits",
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": code_commit(),
        "seed": targets.seed,
        "targets": {"val": targets.val, "test": targets.test, "trials": targets.trials},
        "cap_per_label_site": cap,
        "sites_per_split": split.value_counts().to_dict(),
        "annotations_per_split": counts.groupby(split).sum().T.to_dict(),
        "eval_clips": len(clips),
        "eval_clips_per_split": pd.crosstab(clips["label"], clips["split"]).to_dict(),
    }
    (results_dir / "splits_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("splits"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--cap", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    summary = build(
        args.annotations,
        args.out_dir,
        args.results_dir,
        list_objects(),
        SplitTargets(seed=args.seed),
        args.cap,
    )
    print(json.dumps({"eval_clips": summary["eval_clips"], "sites": summary["sites_per_split"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
