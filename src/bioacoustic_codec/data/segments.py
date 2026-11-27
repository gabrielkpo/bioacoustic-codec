"""Training segment list: fixed-length windows of train-site audio that hold annotations.

Usage: python -m bioacoustic_codec.data.segments --annotations data/Annotations.csv
Writes splits/train_segments.csv.gz and results/train_segments_summary.json.

File lengths are not known without reading every header, so segments are placed on
a fixed grid and only where an annotation says there is sound: every grid cell in which
a killer whale annotation starts, the cells next to it, and a capped number of cells
holding other annotations (humpback, abiotic, undetermined) per site. Labels are
used only to place the segments; the codec never sees them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bioacoustic_codec.data.annotations import attach_objects, index_audio_objects, load_annotations
from bioacoustic_codec.data.remote import list_objects
from bioacoustic_codec.data.splits import label_column
from bioacoustic_codec.provenance import code_commit

COLUMNS = ["split", "kind", "Dataset", "Provider", "Object", "ObjectSize", "start_s", "duration_s"]


def train_segments(
    df: pd.DataFrame,
    assign: dict[str, str],
    segment_s: float = 10.0,
    neighbours: int = 1,
    cap_other_per_site: int = 1800,
    seed: int = 0,
) -> pd.DataFrame:
    """Grid cells of train-site files to extract, one row per cell.

    ``kind`` is ``kw`` (cell in which a killer whale annotation starts), ``context`` (within
    ``neighbours`` cells of one, inside the annotated span of the file) or ``other``.
    """
    d = df.dropna(subset=["Object"]).copy()
    d = d[d["Dataset"].map(assign) == "train"]
    d["cell"] = np.floor(d["FileBeginSec"] / segment_s).astype(int)
    d["kw"] = label_column(d).str.startswith("KW_")
    keys = ["Dataset", "Provider", "Object", "ObjectSize"]
    cells: pd.DataFrame = d.groupby([*keys, "cell"], as_index=False).agg(kw=("kw", "any"))
    last = cells.groupby("Object")["cell"].transform("max")

    kw = cells[cells["kw"]]
    shifted = []
    for step in range(-neighbours, neighbours + 1):
        if step:
            near = kw.assign(cell=kw["cell"] + step, last=last[kw.index])
            shifted.append(near[(near["cell"] >= 0) & (near["cell"] <= near["last"])])
    context = pd.concat(shifted) if shifted else kw.iloc[:0]
    context = context[[*keys, "cell"]].drop_duplicates()

    other = cells[~cells["kw"]]
    other = other.sample(frac=1.0, random_state=seed)
    other = other.groupby("Dataset").head(cap_other_per_site)

    out = pd.concat(
        [kw.assign(kind="kw"), context.assign(kind="context"), other.assign(kind="other")]
    )
    # a cell keeps its first kind: kw, then context, then other
    out = out.drop_duplicates(subset=["Object", "cell"], keep="first")
    out = out.assign(split="train", start_s=out["cell"] * segment_s, duration_s=segment_s)
    return out[COLUMNS].sort_values(["Dataset", "Object", "start_s"]).reset_index(drop=True)


def build(
    annotations: Path,
    sites: Path,
    out_dir: Path,
    results_dir: Path,
    objects: Iterable[dict[str, Any]],
    segment_s: float,
    cap: int,
    seed: int,
) -> dict[str, Any]:
    df = attach_objects(load_annotations(annotations), index_audio_objects(objects))
    assign = json.loads(sites.read_text())
    seg = train_segments(df, assign, segment_s=segment_s, cap_other_per_site=cap, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    seg.to_csv(
        out_dir / "train_segments.csv.gz",
        index=False,
        float_format="%.1f",
        compression={"method": "gzip", "mtime": 0},
    )
    hours = seg.groupby("Dataset")["duration_s"].sum() / 3600
    summary = {
        "run": "build_train_segments",
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": code_commit(),
        "seed": seed,
        "segment_s": segment_s,
        "cap_other_per_site": cap,
        "segments": len(seg),
        "hours": round(float(hours.sum()), 2),
        "files": int(seg["Object"].nunique()),
        "segments_per_kind": seg["kind"].value_counts().to_dict(),
        "hours_per_site": hours.round(2).to_dict(),
    }
    (results_dir / "train_segments_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--sites", type=Path, default=Path("splits/sites.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("splits"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--segment-s", type=float, default=10.0)
    parser.add_argument("--cap-other", type=int, default=1800, help="other cells kept per site")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    summary = build(
        args.annotations,
        args.sites,
        args.out_dir,
        args.results_dir,
        list_objects(),
        args.segment_s,
        args.cap_other,
        args.seed,
    )
    print(json.dumps({k: summary[k] for k in ("segments", "hours", "files")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
