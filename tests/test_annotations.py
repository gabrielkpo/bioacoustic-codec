from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bioacoustic_codec.data.annotations import (
    attach_objects,
    index_audio_objects,
    load_annotations,
    summarize,
)

HEADER = (
    '"","Soundfile","Dataset","LowFreqHz","HighFreqHz","FileEndSec","UTC","FileBeginSec",'
    '"ClassSpecies","KW","KW_certain","Ecotype","Provider","AnnotationLevel","FilePath","FileOk"'
)
CSV = (
    HEADER
    + """
"1","a.flac","SiteA",100,200,2.5,"t",2.0,"KW",1,1,"SRKW","P1","Call","x",TRUE
"2","a.flac","SiteA",100,200,4.0,"t",3.0,"KW",1,1,"TKW","P1","Call","x",TRUE
"3","b.wav","SiteB",100,200,1.0,"t",0.5,"HW",0,NA,NA,"P2","Detection","x",TRUE
"4","gone.wav","SiteC",100,200,1.0,"t",0.0,"AB",0,NA,NA,"P2","File","x",TRUE
"""
)


@pytest.fixture
def df(tmp_path: Path) -> pd.DataFrame:
    p = tmp_path / "a.csv"
    p.write_text(CSV)
    return load_annotations(p)


def test_load_adds_duration(df: pd.DataFrame) -> None:
    assert list(df["Duration"]) == [0.5, 1.0, 0.5, 1.0]
    assert not any(c.startswith("Unnamed") for c in df.columns)


def test_index_and_attach(df: pd.DataFrame) -> None:
    objects: list[dict[str, object]] = [
        {"name": "c/p1/audio/s/a.flac", "size": 10},
        {"name": "c/p2/audio/s/b.wav", "size": "20"},
        {"name": "c/p2/annotations/b.csv", "size": 1},
    ]
    index = index_audio_objects(objects)
    assert index == {"a.flac": ("c/p1/audio/s/a.flac", 10), "b.wav": ("c/p2/audio/s/b.wav", 20)}
    out = attach_objects(df, index)
    assert out["Object"].isna().sum() == 1
    summary = summarize(out)
    assert summary["files_missing_from_bucket"] == 1
    assert summary["ecotype_calls"] == {"SRKW": 1, "TKW": 1}
    assert summary["sites_per_ecotype"] == {"SRKW": 1, "TKW": 1}
    assert summary["audio_files"] == 3


def test_duplicate_names_rejected() -> None:
    with pytest.raises(ValueError):
        index_audio_objects(
            [{"name": "x/audio/a.wav", "size": 1}, {"name": "y/audio/a.wav", "size": 1}]
        )
