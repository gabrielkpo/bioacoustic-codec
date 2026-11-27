"""Stage 0 check: round trip of 80 clips through off-the-shelf Mimi and DAC (no score kept)."""

import glob
import json
import os
import subprocess
import sys
import time

src = os.path.dirname(glob.glob("/kaggle/input/**/COMMIT", recursive=True)[0])
subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        glob.glob(f"{src}/*.whl")[0],
        "descript-audio-codec==1.0.0",
    ]
)

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

from bioacoustic_codec.eval.metrics import mel_distance, si_sdr

man_path = glob.glob("/kaggle/input/**/eval_clips/manifest.csv", recursive=True)[0]
root = os.path.dirname(man_path)
man = pd.read_csv(man_path)
man = man[man.status.isin(["ok", "exists"]) & (man.split == "train")]
sample = man.groupby("label").head(10)
dev = "cuda" if torch.cuda.is_available() else "cpu"
record = {
    "run": "stage0_roundtrip",
    "code_commit": open(f"{src}/COMMIT").read().strip(),
    "device": dev,
    "clips": len(sample),
    "torch": torch.__version__,
    "systems": {},
}


def load(path, rate):
    x, sr = sf.read(os.path.join(root, path), dtype="float32")
    assert sr == 48000, sr
    return resample_poly(x, rate, 48000).astype(np.float32) if rate != 48000 else x


# --- Mimi
from transformers import MimiModel

mimi = (
    MimiModel.from_pretrained("kyutai/mimi", revision="89091b3e466eb6a9d11e537bf26b144f194978f7")
    .to(dev)
    .eval()
)
# --- DAC
import dac

dac_model = dac.DAC.load(dac.utils.download(model_type="44khz")).to(dev).eval()


def run_mimi(x):
    with torch.no_grad():
        t = torch.from_numpy(x)[None, None].to(dev)
        codes = mimi.encode(t, num_quantizers=8).audio_codes
        y = mimi.decode(codes).audio_values[0, 0].cpu().numpy()
    return codes.cpu().numpy(), y


def run_dac(x):
    with torch.no_grad():
        t = dac_model.preprocess(torch.from_numpy(x)[None, None].to(dev), 44100)
        z, codes, _, _, _ = dac_model.encode(t)
        y = dac_model.decode(z)[0, 0].cpu().numpy()
    return codes.cpu().numpy(), y


for name, rate, fn in (("mimi", 24000, run_mimi), ("dac_44khz", 44100, run_dac)):
    rows, t0 = [], time.time()
    for path in sample.path:
        x = load(path, rate)
        codes, y = fn(x)
        assert np.isfinite(y).all(), "non-finite output"
        rows.append(
            {
                "codebooks": int(codes.shape[1]),
                "frames": int(codes.shape[2]),
                "in_samples": int(x.size),
                "out_samples": int(y.size),
                "code_min": int(codes.min()),
                "code_max": int(codes.max()),
                "silent_in": bool(np.abs(x).max() == 0),
                "mel": None if np.abs(x).max() == 0 else mel_distance(x, y, rate),
                "si_sdr": None if np.abs(x).max() == 0 else si_sdr(x, y),
            }
        )
    d = pd.DataFrame(rows)
    record["systems"][name] = {
        "rate": rate,
        "seconds": round(time.time() - t0, 1),
        "codebooks": sorted(d.codebooks.unique().tolist()),
        "frame_rate": round(float((d.frames / (d.in_samples / rate)).median()), 2),
        "length_ratio_min": round(float((d.out_samples / d.in_samples).min()), 4),
        "length_ratio_max": round(float((d.out_samples / d.in_samples).max()), 4),
        "code_range": [int(d.code_min.min()), int(d.code_max.max())],
        "silent_inputs": int(d.silent_in.sum()),
        "mel_finite": bool(np.isfinite(d.mel.dropna().astype(float)).all()),
    }
json.dump(record, open("/kaggle/working/stage0_roundtrip.json", "w"), indent=2)
print(json.dumps(record, indent=2))
