from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import soundfile as sf

from bioacoustic_codec.data import extract as ex


def _reader(
    name: str, size: int, start: float, dur: float
) -> tuple[npt.NDArray[np.float32], int, int]:
    if "bad" in name:
        raise OSError("unreachable")
    rate = 96000
    t = np.arange(int(dur * rate)) / rate
    return (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), rate, 42


def _clips() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["train", "test", "test"],
            "label": ["KW_SRKW", "HW", "AB"],
            "Object": ["a/audio/x.wav", "a/audio/y.flac", "a/audio/bad.wav"],
            "ObjectSize": [10, 10, 10],
            "start_s": [0.0, 1.0, 2.0],
            "duration_s": [0.5, 0.5, 0.5],
        }
    )


def test_resample_changes_rate_and_keeps_tone() -> None:
    rate, target = 96000, 48000
    t = np.arange(rate) / rate
    x = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    y = ex.resample(x, rate, target)
    assert len(y) == target
    peak = np.argmax(np.abs(np.fft.rfft(y)))
    assert abs(peak - 1000) <= 1
    assert ex.resample(x, rate, rate) is not None


def test_extract_writes_flac_manifest_and_resumes(tmp_path: Path) -> None:
    manifest = ex.extract(_clips(), tmp_path, 48000, workers=2, reader=_reader)
    assert list(manifest["status"].str.split(":").str[0]) == ["ok", "ok", "error"]
    first = tmp_path / str(manifest.loc[0, "path"])
    data, rate = sf.read(first)
    assert rate == 48000 and len(data) == 24000
    assert (tmp_path / "manifest.csv").exists()
    again = ex.extract(_clips(), tmp_path, 48000, workers=2, reader=_reader)
    assert list(again["status"])[:2] == ["exists", "exists"]
    assert list(again["source_rate"])[:2] == [96000, 96000]


def test_clip_id_is_stable() -> None:
    assert ex.clip_id("o", 1.0, 5.0) == ex.clip_id("o", 1.0, 5.0)
    assert ex.clip_id("o", 1.0, 5.0) != ex.clip_id("o", 1.001, 5.0)


def test_main_with_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv = tmp_path / "c.csv"
    _clips().iloc[:2].to_csv(csv, index=False)
    monkeypatch.setattr(ex, "read_segment", _reader)
    code = ex.main(["--clips", str(csv), "--out", str(tmp_path / "o"), "--limit", "2"])
    assert code == 0


def test_very_quiet_source_keeps_its_resolution(tmp_path: Path) -> None:
    rate = 48000
    t = np.arange(rate) / rate
    quiet = (2e-5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)  # under one 16-bit step

    def reader(
        name: str, size: int, start: float, dur: float
    ) -> tuple[npt.NDArray[np.float32], int, int]:
        return quiet, rate, 1

    row = {"split": "train", "Object": "a/audio/q.wav", "ObjectSize": 1, "start_s": 0.0}
    out = ex.extract_one({**row, "duration_s": 1.0}, tmp_path, rate, reader)
    assert out["status"] == "ok"
    written, _ = sf.read(tmp_path / out["path"], dtype="float64")
    assert sf.info(tmp_path / out["path"]).subtype == "PCM_24"
    error = written - quiet
    assert 10 * np.log10(np.mean(quiet**2) / np.mean(error**2)) > 30  # dB


def test_manifest_holds_source_integrity_and_keeps_it_on_resume(tmp_path: Path) -> None:
    rate = 16000

    def reader(
        name: str, size: int, start: float, dur: float
    ) -> tuple[npt.NDArray[np.float32], int, int]:
        rng = np.random.default_rng(len(name))
        x = 0.5 * rng.standard_normal(int(dur * rate))
        if "sat" in name:
            x = np.clip(x, -0.2, 0.2)
        if "short" in name:
            x = x[: x.size // 2]
        return x.astype(np.float32), rate, 7

    clips = pd.DataFrame(
        {
            "split": ["train"] * 3,
            "Object": ["a/audio/clean.wav", "a/audio/sat.wav", "a/audio/short.wav"],
            "ObjectSize": [1, 1, 1],
            "start_s": [0.0, 0.0, 0.0],
            "duration_s": [1.0, 1.0, 1.0],
        }
    )
    table = ex.extract(clips, tmp_path, 48000, workers=1, reader=reader)
    assert set(ex.SOURCE_CHECKS) <= set(table.columns)
    first = {str(r["Object"]): r for r in table.to_dict("records")}
    assert float(first["a/audio/clean.wav"]["source_saturated_fraction"]) == 0.0
    assert float(first["a/audio/sat.wav"]["source_saturated_fraction"]) > 0.3
    assert float(first["a/audio/short.wav"]["source_seconds"]) == pytest.approx(0.5)
    resumed = ex.extract(clips, tmp_path, 48000, workers=1, reader=reader)
    assert (resumed["status"] == "exists").all()
    again = {str(r["Object"]): r for r in resumed.to_dict("records")}
    for name, row in first.items():
        for col in ex.CARRIED:
            assert float(again[name][col]) == pytest.approx(float(row[col]))
    on_disk = pd.read_csv(tmp_path / "manifest.csv")
    assert on_disk["source_saturated_fraction"].notna().all()


def test_empty_read_is_recorded_not_raised(tmp_path: Path) -> None:
    def reader(
        name: str, size: int, start: float, dur: float
    ) -> tuple[npt.NDArray[np.float32], int, int]:
        return np.zeros(0, dtype=np.float32), 16000, 0

    row = {"split": "train", "Object": "a/audio/e.wav", "ObjectSize": 1, "start_s": 9.0}
    out = ex.extract_one({**row, "duration_s": 1.0}, tmp_path, 48000, reader)
    assert out["source_seconds"] == 0.0 and out["source_silent"] is True
    assert out["status"] == "empty"
    assert not (tmp_path / out["path"]).exists()  # an empty FLAC file cannot be read back
    again = ex.extract_one({**row, "duration_s": 1.0}, tmp_path, 48000, reader)
    assert again["status"] == "empty"


def test_limit_spreads_over_kinds_of_a_segment_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    segments = pd.DataFrame(
        {
            "split": ["train"] * 6,
            "kind": ["kw", "kw", "kw", "context", "context", "other"],
            "Object": [f"a/audio/s{i}.wav" for i in range(6)],
            "ObjectSize": [10] * 6,
            "start_s": [0.0] * 6,
            "duration_s": [0.5] * 6,
        }
    )
    csv = tmp_path / "segments.csv"
    segments.to_csv(csv, index=False)
    monkeypatch.setattr(ex, "read_segment", _reader)
    assert ex.main(["--clips", str(csv), "--out", str(tmp_path / "o"), "--limit", "3"]) == 0
    written = pd.read_csv(tmp_path / "o" / "manifest.csv")
    assert sorted(written["kind"]) == ["context", "kw", "other"]
