from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from bioacoustic_codec.data import probe
from tests.test_annotations import CSV


def _objects(prefix: str = "") -> Iterator[dict[str, Any]]:
    yield {"name": "c/p1/audio/s/a.flac", "size": 1000}
    yield {"name": "c/p2/audio/s/b.wav", "size": 2000}


def _read(
    name: str, size: int, start: float, dur: float
) -> tuple[npt.NDArray[np.float32], int, int]:
    if name.endswith(".wav"):
        raise OSError("boom")
    return np.zeros(int(dur * 10), np.float32), 10, 123


def test_probe_writes_run_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    csv = tmp_path / "a.csv"
    csv.write_text(CSV)
    out = tmp_path / "r" / "probe.json"
    monkeypatch.setattr(probe, "list_objects", _objects)
    monkeypatch.setattr(probe, "read_segment", _read)
    code = probe.main(["--annotations", str(csv), "--out", str(out), "--per-provider", "2"])
    record = json.loads(out.read_text())
    assert code == 1  # one failed read
    assert record["reads_ok"] == 1
    assert record["reads_failed"] == 1
    assert record["corpus_summary"]["files_missing_from_bucket"] == 1
    assert record["median_bytes_fetched"] == 123
    assert record["code_commit"]
