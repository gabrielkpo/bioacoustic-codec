from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from bioacoustic_codec.data.segments import build, main, train_segments


def _row(site: str, obj: str, begin: float, species: str = "KW") -> dict[str, object]:
    return {
        "Soundfile": obj,
        "Dataset": site,
        "Provider": "p",
        "ClassSpecies": species,
        "Ecotype": "SRKW" if species == "KW" else None,
        "FileBeginSec": begin,
        "FileEndSec": begin + 1.0,
        "Object": f"c/audio/{obj}",
        "ObjectSize": 1000,
    }


def _frame() -> pd.DataFrame:
    rows = [
        _row("a", "f1.wav", 25.0),  # kw cell 2, neighbours 1 and 3
        _row("a", "f1.wav", 27.0),  # same cell
        _row("a", "f1.wav", 31.0, "HW"),  # cell 3: context wins over other
        _row("a", "f1.wav", 55.0, "HW"),  # cell 5: other
        _row("a", "f2.wav", 3.0),  # kw cell 0, last cell of the file: no neighbour
        _row("b", "f3.wav", 12.0),  # test site: dropped
    ]
    rows += [_row("a", "f4.wav", 10.0 * k, "HW") for k in range(6)]
    return pd.DataFrame(rows)


ASSIGN = {"a": "train", "b": "test"}


def test_segments_kinds_and_bounds() -> None:
    seg = train_segments(_frame(), ASSIGN, cap_other_per_site=100)
    assert set(seg["Dataset"]) == {"a"}
    assert not seg.duplicated(["Object", "start_s"]).any()
    f1 = seg[seg["Object"] == "c/audio/f1.wav"].set_index("start_s")["kind"].to_dict()
    assert f1 == {10.0: "context", 20.0: "kw", 30.0: "context", 50.0: "other"}
    f2 = seg[seg["Object"] == "c/audio/f2.wav"]
    assert f2["start_s"].tolist() == [0.0]
    assert (seg["duration_s"] == 10.0).all()


def test_cap_on_other_cells_is_per_site_and_seeded() -> None:
    a = train_segments(_frame(), ASSIGN, cap_other_per_site=2, seed=1)
    b = train_segments(_frame(), ASSIGN, cap_other_per_site=2, seed=1)
    assert (a["kind"] == "other").sum() == 2
    pd.testing.assert_frame_equal(a, b)


def test_no_neighbours() -> None:
    seg = train_segments(_frame(), ASSIGN, neighbours=0, cap_other_per_site=0)
    assert set(seg["kind"]) == {"kw"}


def _write_inputs(tmp_path: Path) -> tuple[Path, Path, list[dict[str, object]]]:
    df = _frame()
    ann = tmp_path / "Annotations.csv"
    df.drop(columns=["Object", "ObjectSize"]).to_csv(ann, index=False)
    sites = tmp_path / "sites.json"
    sites.write_text(json.dumps(ASSIGN))
    objects = [{"name": o, "size": 1000} for o in sorted(set(df["Object"]))]
    return ann, sites, objects


def test_build_writes_list_and_record(tmp_path: Path) -> None:
    ann, sites, objects = _write_inputs(tmp_path)
    summary = build(ann, sites, tmp_path / "s", tmp_path / "r", objects, 10.0, 100, 0)
    seg = pd.read_csv(tmp_path / "s" / "train_segments.csv.gz")
    assert len(seg) == summary["segments"] > 0
    record = json.loads((tmp_path / "r" / "train_segments_summary.json").read_text())
    assert record["hours"] == round(len(seg) * 10 / 3600, 2)
    first = (tmp_path / "s" / "train_segments.csv.gz").read_bytes()
    build(ann, sites, tmp_path / "s", tmp_path / "r", objects, 10.0, 100, 0)
    assert (tmp_path / "s" / "train_segments.csv.gz").read_bytes() == first


def test_main(tmp_path: Path, monkeypatch: object) -> None:
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    ann, sites, objects = _write_inputs(tmp_path)
    monkeypatch.setattr("bioacoustic_codec.data.segments.list_objects", lambda: objects)
    out, res = tmp_path / "s", tmp_path / "r"
    args = ["--annotations", str(ann), "--sites", str(sites)]
    assert main([*args, "--out-dir", str(out), "--results-dir", str(res)]) == 0
    assert (out / "train_segments.csv.gz").exists()
