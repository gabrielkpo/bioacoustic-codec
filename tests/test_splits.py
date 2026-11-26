from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd
import pytest

from bioacoustic_codec.data.build_splits import build
from bioacoustic_codec.data.splits import (
    SplitTargets,
    eval_clips,
    label_column,
    search_site_split,
)


def _annotations(n_sites: int = 9) -> pd.DataFrame:
    rows = []
    ecos = ["NRKW", "OKW", "SAR", "SRKW", "TKW"]
    for s in range(n_sites):
        for k in range(30):
            eco = ecos[(s + k % 2) % 5]
            rows.append(
                {
                    "Soundfile": f"s{s}_{k % 3}.wav",
                    "Dataset": f"site{s}",
                    "Provider": f"p{s % 2}",
                    "ClassSpecies": "KW" if k % 5 else "HW",
                    "Ecotype": eco if k % 5 else None,
                    "FileBeginSec": float(k * 10),
                    "FileEndSec": float(k * 10 + 1),
                    "Object": f"c/audio/s{s}_{k % 3}.wav",
                    "ObjectSize": 1000,
                }
            )
    return pd.DataFrame(rows)


def test_label_column() -> None:
    df = pd.DataFrame(
        {"ClassSpecies": ["KW", "KW", "HW"], "Ecotype": ["SRKW", None, None]},
    )
    assert list(label_column(df)) == ["KW_SRKW", "KW_unknown", "HW"]


def test_split_keeps_ecotypes_on_both_sides() -> None:
    df = _annotations()
    df["label"] = label_column(df)
    counts = pd.crosstab(df["Dataset"], df["label"])
    assign = search_site_split(counts, SplitTargets(trials=3000, seed=1))
    split = pd.Series(assign)
    by_split = counts.groupby(split).sum()
    for eco in ["NRKW", "OKW", "SAR", "SRKW", "TKW"]:
        per_split = by_split[f"KW_{eco}"].to_dict()
        assert per_split["train"] > 0
        assert per_split["test"] > 0
    assert set(assign) == set(counts.index)


def test_split_without_sites_raises() -> None:
    counts = pd.DataFrame(columns=[f"KW_{e}" for e in ["NRKW", "OKW", "SAR", "SRKW", "TKW"]])
    with pytest.raises(ValueError):
        search_site_split(counts, SplitTargets(trials=10))


def test_eval_clips_caps_and_avoids_overlap() -> None:
    df = _annotations(3)
    assign = {"site0": "train", "site1": "val", "site2": "test"}
    clips = eval_clips(df, assign, clip_s=5.0, cap_per_label_site=3)
    assert (clips.groupby(["label", "Dataset"]).size() <= 3).all()
    for _, g in clips.groupby("Object"):
        starts = sorted(g["start_s"])
        assert all(b - a >= 5.0 for a, b in itertools.pairwise(starts))
    assert set(clips["split"]) <= {"train", "val", "test"}
    assert (clips["start_s"] >= 0).all()


def test_build_writes_files(tmp_path: Path) -> None:
    csv = tmp_path / "a.csv"
    df = _annotations()
    raw = df.drop(columns=["Object", "ObjectSize"])
    raw["Unnamed: 0"] = 0
    raw["AnnotationLevel"] = "Call"
    raw.to_csv(csv, index=False)
    objects = [{"name": f"c/audio/s{s}_{k}.wav", "size": 1000} for s in range(9) for k in range(3)]
    summary = build(
        csv,
        tmp_path / "splits",
        tmp_path / "res",
        objects,
        SplitTargets(trials=3000, seed=1),
        cap=10,
    )
    sites = json.loads((tmp_path / "splits" / "sites.json").read_text())
    clips = pd.read_csv(tmp_path / "splits" / "eval_clips.csv")
    assert len(sites) == 9
    assert summary["eval_clips"] == len(clips) > 0
    assert (tmp_path / "res" / "splits_summary.json").exists()
