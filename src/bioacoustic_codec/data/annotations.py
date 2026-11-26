"""Load the corpus annotations and link them to audio objects in the bucket."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

ECOTYPES = ("NRKW", "OKW", "SAR", "SRKW", "TKW")
SPECIES = ("KW", "HW", "AB", "UndBio")


def load_annotations(path: Path) -> pd.DataFrame:
    """Load ``Annotations.csv`` with the columns used downstream."""
    df = pd.read_csv(path, low_memory=False)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["Duration"] = df["FileEndSec"] - df["FileBeginSec"]
    return df


def index_audio_objects(objects: Iterable[dict[str, object]]) -> dict[str, tuple[str, int]]:
    """Map each audio file name to (object name, size). Names must be unique."""
    index: dict[str, tuple[str, int]] = {}
    for obj in objects:
        name = str(obj["name"])
        if "/audio/" not in name:
            continue
        base = os.path.basename(name)
        if base in index:
            raise ValueError(f"duplicate audio file name in bucket: {base}")
        size = obj["size"]
        index[base] = (name, int(size) if isinstance(size, int | str) else 0)
    return index


def attach_objects(df: pd.DataFrame, index: dict[str, tuple[str, int]]) -> pd.DataFrame:
    """Add ``Object`` and ``ObjectSize`` columns; NaN when the file is not in the bucket."""
    out = df.copy()
    out["Object"] = out["Soundfile"].map(lambda f: index.get(f, (None, None))[0])
    out["ObjectSize"] = out["Soundfile"].map(lambda f: index.get(f, (None, None))[1])
    return out


def summarize(df: pd.DataFrame) -> dict[str, object]:
    """Counts used to plan clip extraction and the deployment split."""
    kw = df[df["ClassSpecies"] == "KW"]
    eco = kw[kw["Ecotype"].isin(ECOTYPES)]
    sites_per_ecotype = eco.groupby("Ecotype")["Dataset"].nunique().to_dict()
    return {
        "annotations": len(df),
        "audio_files": int(df["Soundfile"].nunique()),
        "files_missing_from_bucket": int(df.loc[df["Object"].isna(), "Soundfile"].nunique())
        if "Object" in df
        else None,
        "species": df["ClassSpecies"].value_counts().to_dict(),
        "ecotype_calls": eco["Ecotype"].value_counts().to_dict(),
        "sites": int(df["Dataset"].nunique()),
        "sites_per_ecotype": {k: int(v) for k, v in sites_per_ecotype.items()},
        "annotation_level": df["AnnotationLevel"].value_counts().to_dict(),
        "median_duration_s": float(df["Duration"].median()),
    }
