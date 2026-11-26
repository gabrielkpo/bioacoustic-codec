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
