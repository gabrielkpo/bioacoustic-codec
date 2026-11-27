"""Stage 2a of the protocol: off-the-shelf Mimi (M) and DAC (D0) on train and validation sites.

Runs on Kaggle with a GPU (inputs: the dataset holding the package wheel, and the output
of the clip extraction). Test sites are not read: stage 2b repeats the scoring on them
once this run has been checked. Local trial: STAGE2_CLIPS=<dir with manifest.csv>.

Measures, with the preprocessing of protocol version 1.3:
- probing per codebook level (level k alone, and levels 1 to k summed), call and clip
  summaries, for M and D0, next to A (AVES layer 12) and S (log-mel);
- chance over 20 shuffles, within-site scores, site leakage;
- the call-removed control: the longest stretch away from every annotation is encoded
  on its own by each system;
- the level check: M and D0 at -45 dB, -25 dB and without preprocessing;
- reconstruction on validation sites (D0 truncated to 1, 2, 4 and 9 levels);
- the speech control on 200 LibriSpeech test-clean utterances.
Writes stage2a.json, stage2a_reconstruction.csv and stage2a_features.npz.
"""

import glob
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

DAC_VERSION = "1.0.0"
MIMI_REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"
LOCAL = os.environ.get("STAGE2_CLIPS")
OUT = os.environ.get("STAGE2_OUT", "/kaggle/working")
LIMIT = int(os.environ.get("STAGE2_LIMIT", "0"))
if not LOCAL:
    src = os.path.dirname(glob.glob("/kaggle/input/**/COMMIT", recursive=True)[0])
    wheel = glob.glob(f"{src}/*.whl")[0]
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            wheel,
            f"descript-audio-codec=={DAC_VERSION}",
        ]
    )

import dac
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from joblib import Parallel, delayed
from transformers import MimiModel

from bioacoustic_codec.data.annotations import attach_objects, index_audio_objects, load_annotations
from bioacoustic_codec.data.extract import resample
from bioacoustic_codec.data.remote import http_range, list_objects, object_url
from bioacoustic_codec.data.splits import label_column
from bioacoustic_codec.eval.features import log_mel_frames
from bioacoustic_codec.eval.pooling import call_window, longest_free_stretch, pool
from bioacoustic_codec.eval.probing import (
    balanced_accuracy,
    fit_probe,
    fit_shuffled,
    interval,
    macro_auc,
    paired_difference,
)
from bioacoustic_codec.eval.reconstruction import reconstruction_scores
from bioacoustic_codec.fetch import download_verified, sha256_file
from bioacoustic_codec.signal.analysis import event_windows
from bioacoustic_codec.signal.preprocess import PreprocessConfig, preprocess

RATE = 48000
SYSTEM_RATE = {"M": 24000, "D": 44100, "A": 16000}
CUTOFF = 200.0
VARIANTS = {
    "protocol": PreprocessConfig(highpass_hz=CUTOFF, level="floor", target_db=-45),
    "level25": PreprocessConfig(highpass_hz=CUTOFF, level="floor", target_db=-25),
    "none": None,  # the stored clip as it is
}
SPEECH = PreprocessConfig(level="rms", target_db=-25)
AVES_URL = "https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio"
AVES_SHA256 = {
    "pt": "7a7dfaff2ea0b617cae1d82d7831e766be2a9ac00e37962a26f0a1b285be2530",
    "config": "5c6ad4a9469bfa0f4ca705eed0cb814241048546833cbd291a32a6082ed96dc9",
}
AVES_LAYER = 12
LIBRISPEECH_URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
ECOTYPES = ("KW_NRKW", "KW_OKW", "KW_SAR", "KW_SRKW", "KW_TKW")
SPECIES = {"HW": "humpback", "AB": "abiotic", **dict.fromkeys(ECOTYPES, "killer_whale")}
LEVELS = {"M": (1, 2, 4, 8), "D": (1, 2, 4, 9)}
SHUFFLES = 20
RESAMPLES = 1000
MODES = ("call", "clip")

if LOCAL:
    man_path = os.path.join(LOCAL, "manifest.csv")
    objects = json.load(open("data/objects.json"))
    ann_path = "data/Annotations.csv"
else:
    man_path = glob.glob("/kaggle/input/**/eval_clips/manifest.csv", recursive=True)[0]
    objects = list(list_objects())
    ann_object = next(o for o in objects if o["name"].endswith("/Annotations.csv"))
    ann_path = os.path.join(OUT, "Annotations.csv")
    with open(ann_path, "wb") as out:
        out.write(http_range(object_url(ann_object["name"]), 0, int(ann_object["size"]) - 1))
ROOT = os.path.dirname(man_path)
manifest = pd.read_csv(man_path)
manifest = manifest[manifest.status.isin(["ok", "exists"]) & manifest.split.isin(["train", "val"])]
if "source_seconds" in manifest:  # clips without signal are excluded (protocol, section 3.1)
    manifest = manifest[manifest.source_seconds >= 0.5]
if LIMIT:
    manifest = manifest.groupby(["split", "label"]).head(LIMIT)
manifest = manifest.reset_index(drop=True)
annotations = attach_objects(load_annotations(ann_path), index_audio_objects(objects))
annotations = annotations[annotations.Object.isin(set(manifest.Object))].copy()
annotations["label"] = label_column(annotations)
BY_FILE = {obj: g for obj, g in annotations.groupby("Object")}
if not LOCAL:
    os.remove(ann_path)


def prepare(row):
    """CPU part for one clip: windows, preprocessed waves at each system rate, log-mel."""
    out = {"index": row["index"], "ok": False}
    try:
        x, rate = sf.read(os.path.join(ROOT, row["path"]), dtype="float64")
    except sf.LibsndfileError:
        return out
    assert rate == RATE, rate
    clip_s = x.size / rate
    in_file = BY_FILE.get(row["Object"])
    if in_file is None:
        return out
    everything = event_windows(in_file, row["Object"], row["start_s"], clip_s)
    own_rows = in_file[in_file.label == row["label"]]
    own = event_windows(own_rows, row["Object"], row["start_s"], clip_s)
    centres = ((own_rows.FileBeginSec + own_rows.FileEndSec) / 2).to_numpy(dtype=float)
    built = np.abs(np.clip(centres - row["duration_s"] / 2, 0.0, None) - row["start_s"]) < 2e-3
    target = float(centres[built][0] - row["start_s"]) if built.any() else None
    call = call_window(own, clip_s, target_s=target)
    stretch = longest_free_stretch(everything, clip_s)
    out |= {"clip_s": clip_s, "call": call, "annotated": everything, "stretch": stretch}
    out |= {"waves": {}, "mel": {}, "source_rate": float(row["source_rate"])}
    variants = ("protocol", "level25", "none") if row["label"] in ECOTYPES else ("protocol",)
    for name in variants:
        config = VARIANTS[name]
        if config is None:
            y = x
        else:
            y, info = preprocess(x, rate, config)
            if info.silent:
                if name == "protocol":
                    return out
                continue
        systems = ("M", "D", "A") if name == "protocol" else ("M", "D")
        out["waves"][name] = {
            s: resample(y.astype(np.float32), RATE, SYSTEM_RATE[s]) for s in systems
        }
        if name == "protocol":
            frames = log_mel_frames(y, rate, CUTOFF, 12000.0)
            out["mel"] = {m: pool(frames, clip_s, m, call, everything) for m in MODES}
            if stretch is not None:
                part = y[int(stretch[0] * rate) : int(stretch[1] * rate)]
                out["mel"]["removed"] = log_mel_frames(part, rate, CUTOFF, 12000.0).mean(axis=0)
    out["ok"] = True
    return out


def load_aves(device):
    """AVES (bio, TorchAudio port), with both files checked against their SHA-256."""
    weights = download_verified(AVES_URL + ".pt", Path(OUT) / "aves.pt", AVES_SHA256["pt"])
    config_path = Path(OUT) / "aves.model_config.json"
    download_verified(AVES_URL + ".model_config.json", config_path, AVES_SHA256["config"])
    config = json.loads(config_path.read_text())
    model = torchaudio.models.wav2vec2_model(**config, aux_num_out=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()


device = "cuda" if torch.cuda.is_available() else "cpu"
mimi = MimiModel.from_pretrained("kyutai/mimi", revision=MIMI_REVISION).to(device).eval()
dac_model = dac.DAC.load(dac.utils.download(model_type="44khz")).to(device).eval()
aves = load_aves(device)
checks = {"dac_sum_matches_encoder": [], "mimi_frames_per_second": [], "dac_frames_per_second": []}


def tensor(wave):
    return torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))[None, None].to(device)


def mimi_levels(wave):
    """Codes and, for k = 1..8, the quantised latent of levels 1 to k summed: (k, T, 512)."""
    codes = mimi.encode(tensor(wave), num_quantizers=8).audio_codes
    cum = torch.stack([mimi.quantizer.decode(codes[:, :k])[0] for k in range(1, 9)])
    return codes, cum.transpose(1, 2)


def dac_levels(wave):
    """For k = 1..9, the quantised latent of levels 1 to k summed: (k, T, 1024)."""
    z, codes, *_ = dac_model.encode(dac_model.preprocess(tensor(wave), SYSTEM_RATE["D"]))
    parts = [
        q.out_proj(q.decode_code(codes[:, i])) for i, q in enumerate(dac_model.quantizer.quantizers)
    ]
    cum = torch.cumsum(torch.stack([p[0] for p in parts]), dim=0)
    if len(checks["dac_sum_matches_encoder"]) < 20:
        checks["dac_sum_matches_encoder"].append(float((cum[-1] - z[0]).abs().max()))
    return cum.transpose(1, 2)


def features_by_level(cum, levels):
    """Level k alone and levels 1 to k summed, for the reported k: name -> (T, dims)."""
    out = {}
    for k in levels:
        out[f"cum{k}"] = cum[k - 1]
        out[f"alone{k}"] = cum[k - 1] - (cum[k - 2] if k > 1 else 0)
    return out


rows = manifest.reset_index().to_dict("records")
n = len(rows)
store = {}
recon = []
kept = np.zeros(n, dtype=bool)


def put(key, index, vector):
    if vector is None:
        return
    if key not in store:
        store[key] = np.full((n, vector.size), np.nan, dtype=np.float32)
    store[key][index] = vector


def to_np(t):
    return t.float().cpu().numpy()


scorer = ThreadPoolExecutor(max_workers=2)  # reconstruction scores run on the CPU beside the GPU
pending = []


def drain(limit):
    """Collect finished reconstruction scores, waiting while more than ``limit`` are pending."""
    while pending and (len(pending) > limit or pending[0][1].done()):
        base, job = pending.pop(0)
        try:
            recon.append(base | job.result())
        except ValueError:
            continue


t0 = time.time()


def prepared(pool):
    """Clips prepared by the workers, at most ``BATCH`` ahead of the GPU loop.

    ``Pool.imap`` lets the workers run ahead without limit; their results (waves at three
    rates for up to three variants) then pile up in memory faster than the GPU uses them.
    """
    for begin in range(0, len(rows), BATCH):
        yield from pool.map(prepare, rows[begin : begin + BATCH], chunksize=4)


BATCH = 48
with torch.inference_mode(), get_context("fork").Pool(3) as workers:
    for done, item in enumerate(prepared(workers)):
        if not item["ok"]:
            continue
        i, clip_s, call, ann = item["index"], item["clip_s"], item["call"], item["annotated"]
        row = rows[i]
        kept[i] = True
        val = row["split"] == "val"
        for mode, vector in item["mel"].items():
            put(("S", "protocol", "mel", mode), i, vector)
        for variant, waves in item["waves"].items():
            m_codes, m_cum = mimi_levels(waves["M"])
            d_cum = dac_levels(waves["D"])
            if variant == "protocol" and len(checks["mimi_frames_per_second"]) < 20:
                checks["mimi_frames_per_second"].append(m_cum.shape[1] / clip_s)
                checks["dac_frames_per_second"].append(d_cum.shape[1] / clip_s)
            for system, cum in (("M", m_cum), ("D", d_cum)):
                levels = features_by_level(cum, LEVELS[system])
                names = levels if variant == "protocol" else {"alone1": levels["alone1"]}
                modes = MODES if variant == "protocol" else ("call",)
                for name, frames in names.items():
                    frames = to_np(frames)
                    for mode in modes:
                        put((system, variant, name, mode), i, pool(frames, clip_s, mode, call, ann))
            if variant == "protocol":
                layers, _ = aves.extract_features(tensor(waves["A"])[0])
                frames = to_np(layers[AVES_LAYER - 1][0])
                for mode in MODES:
                    put(("A", "protocol", "l12", mode), i, pool(frames, clip_s, mode, call, ann))
                if item["stretch"] is not None:
                    a, b = item["stretch"]
                    cut = {
                        s: w[int(a * SYSTEM_RATE[s]) : int(b * SYSTEM_RATE[s])]
                        for s, w in waves.items()
                    }
                    _, cm = mimi_levels(cut["M"])
                    put(("M", "protocol", "alone1", "removed"), i, to_np(cm[0]).mean(axis=0))
                    cd = dac_levels(cut["D"])
                    put(("D", "protocol", "alone1", "removed"), i, to_np(cd[0]).mean(axis=0))
                    layers, _ = aves.extract_features(tensor(cut["A"])[0])
                    put(
                        ("A", "protocol", "l12", "removed"),
                        i,
                        to_np(layers[AVES_LAYER - 1][0]).mean(axis=0),
                    )
            if not val:
                continue
            base = {"index": i, "variant": variant, "label": row["label"], "site": row["Dataset"]}
            base["file"] = row["Object"]
            for system, ref, makers in (
                ("M", waves["M"], {8: lambda c=m_codes: mimi.decode(c).audio_values[0, 0]}),
                (
                    "D",
                    waves["D"],
                    {
                        k: (lambda k=k, z=d_cum: dac_model.decode(z[k - 1].T[None])[0, 0])
                        for k in (LEVELS["D"] if variant == "protocol" else (9,))
                    },
                ),
            ):
                rate = SYSTEM_RATE[system]
                bands = {"common": (CUTOFF, 12000.0)}
                if system == "D" and item["source_rate"] >= 44100:
                    bands["high"] = (12000.0, 22000.0)
                for k, make in makers.items():
                    job = scorer.submit(
                        reconstruction_scores, ref, to_np(make()), rate, CUTOFF, bands
                    )
                    pending.append((base | {"system": system, "levels": k}, job))
            drain(64)
        if done % 500 == 0:
            print(done, "clips,", round(time.time() - t0), "s", flush=True)
drain(0)
scorer.shutdown()
print("clips used:", int(kept.sum()), "of", n, "in", round(time.time() - t0), "s", flush=True)
# saved before probing, so that a time-out during probing loses nothing that took GPU time
pd.DataFrame(recon).to_csv(os.path.join(OUT, "stage2a_reconstruction.csv"), index=False)
np.savez_compressed(
    os.path.join(OUT, "stage2a_features.npz"),
    labels=manifest.label.to_numpy(dtype=str),
    splits=manifest.split.to_numpy(dtype=str),
    files=manifest.Object.to_numpy(dtype=str),
    sites=manifest.Dataset.to_numpy(dtype=str),
    kept=kept,
    **{"__".join(k): v.astype(np.float16) for k, v in store.items()},
)

# ---- speech control
speech = []
speech_dir = "/tmp/librispeech"  # noqa: S108 (scratch space of the Kaggle machine)
os.makedirs(speech_dir, exist_ok=True)
archive = os.path.join(speech_dir, "test-clean.tar.gz")
if not os.path.exists(archive):
    urllib.request.urlretrieve(LIBRISPEECH_URL, archive)
with tarfile.open(archive) as tar:
    names = sorted(m.name for m in tar if m.isfile() and m.name.endswith(".flac"))
chosen = set(np.random.default_rng(0).choice(names, size=200, replace=False).tolist())
with tarfile.open(archive) as tar, torch.inference_mode():
    for member in tar:
        if member.name not in chosen:
            continue
        data, sr = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float64")
        y, info = preprocess(data[: 5 * sr], sr, SPEECH)
        if info.silent or y.size < sr:
            continue
        for system in ("M", "D"):
            rate = SYSTEM_RATE[system]
            ref = resample(y.astype(np.float32), sr, rate)
            if system == "M":
                codes, _ = mimi_levels(ref)
                est = to_np(mimi.decode(codes).audio_values[0, 0])
            else:
                est = to_np(dac_model.decode(dac_levels(ref)[-1].T[None])[0, 0])
            scores = reconstruction_scores(ref, est, rate, 0.0, {"common": (0.0, 12000.0)})
            speech.append({"utterance": member.name, "system": system} | scores)
print("speech utterances:", len({s["utterance"] for s in speech}), flush=True)

# ---- probing
meta = manifest.assign(kept=kept)
labels = meta.label.to_numpy(dtype=str)
splits = meta.split.to_numpy(dtype=str)
files = meta.Object.to_numpy(dtype=str)
sites = meta.Dataset.to_numpy(dtype=str)


def task_labels(task):
    if task == "ecotype":
        return np.where(np.isin(labels, ECOTYPES), labels, "")
    if task == "ecotype_without_sar":
        return np.where(np.isin(labels, ECOTYPES) & (labels != "KW_SAR"), labels, "")
    if task == "species":
        return np.array([SPECIES.get(v, "") for v in labels])
    raise ValueError(task)


def run_probe(key, task, shuffled=False, seed=0):
    """Train on train sites, choose the strength on val sites, score on val sites."""
    x = store.get(key)
    if x is None:
        return None
    y = task_labels(task)
    have = kept & (y != "") & ~np.isnan(x).any(axis=1)
    tr, va = have & (splits == "train"), have & (splits == "val")
    if len(set(y[tr])) < 2 or len(set(y[va])) < 2:
        return None
    fit = fit_shuffled if shuffled else fit_probe
    probe = fit(x[tr], y[tr], x[va], y[va], seed=seed)
    return {"probe": probe, "proba": probe.proba(x[va]), "y": y[va], "files": files[va], "mask": va}


def auc_of(result, keep=None):
    y, p = result["y"], result["proba"]
    if keep is not None:
        y, p = y[keep], p[keep]
    try:
        return round(macro_auc(y, p, result["probe"].classes), 4)
    except ValueError:
        return None


def summary(result):
    classes = result["probe"].classes

    def auc(y, p):
        return macro_auc(y, p, classes)

    ci = interval(auc, result["y"], result["proba"], result["files"], resamples=RESAMPLES)
    return {
        "clips": len(result["y"]),
        "strength": result["probe"].strength,
        "macro_auc": {
            "value": round(ci.value, 4),
            "low": round(ci.low, 4),
            "high": round(ci.high, 4),
        },
        "balanced_accuracy": round(balanced_accuracy(result["y"], result["proba"], classes), 4),
    }


def difference(a, b, task):
    both = a["mask"] & b["mask"]
    if not both.any() or list(a["probe"].classes) != list(b["probe"].classes):
        return None
    pa, pb = a["proba"][both[a["mask"]]], b["proba"][both[b["mask"]]]
    classes = a["probe"].classes

    def auc(yy, pp):
        return macro_auc(yy, pp, classes)

    d = paired_difference(auc, task_labels(task)[both], pa, pb, files[both], resamples=RESAMPLES)
    return {
        "clips": int(both.sum()),
        "value": round(d.value, 4),
        "low": round(d.low, 4),
        "high": round(d.high, 4),
    }


TASKS = ("ecotype", "ecotype_without_sar", "species")
MAIN = {"M": ("M", "protocol", "alone1"), "D": ("D", "protocol", "alone1")}
MAIN |= {"A": ("A", "protocol", "l12"), "S": ("S", "protocol", "mel")}
grid = [(key, task) for key in store for task in TASKS if key[1] == "protocol" or task == "ecotype"]
fits = Parallel(n_jobs=4, backend="threading")(delayed(run_probe)(k, t) for k, t in grid)
results = dict(zip(grid, fits, strict=True))
record = {
    "run": "stage2a",
    "code_commit": "local trial" if LOCAL else open(f"{src}/COMMIT").read().strip(),
    "date": time.strftime("%Y-%m-%d"),
    "device": device,
    "clips": {
        "listed": n,
        "used": int(kept.sum()),
        "per_split": meta[kept].split.value_counts().to_dict(),
    },
    "preprocessing": {k: (None if v is None else v.ident) for k, v in VARIANTS.items()},
    "limit_per_split_label": LIMIT,
    "provenance": {
        "clip_list_sha256": None if LOCAL else sha256_file(Path(src) / "eval_clips.csv"),
        "manifest_sha256": sha256_file(Path(man_path)),
        "mimi_revision": MIMI_REVISION,
        "dac_version": DAC_VERSION,
        "aves_sha256": AVES_SHA256["pt"],
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
    },
    "checks": {k: [round(v, 4) for v in vals] for k, vals in checks.items()},
    "scores": {
        "/".join(key) + "/" + task: None if r is None else summary(r)
        for (key, task), r in results.items()
    },
}

record["chance"] = {}
for system, base_key in MAIN.items():
    for task in ("ecotype", "species"):
        key = (*base_key, "call")
        runs = Parallel(n_jobs=4, backend="threading")(
            delayed(run_probe)(key, task, True, seed) for seed in range(SHUFFLES)
        )
        values = np.array([auc_of(r) for r in runs if r is not None], dtype=float)
        if values.size:
            record["chance"][f"{system}/{task}"] = {
                "seeds": int(values.size),
                "mean": round(float(values.mean()), 4),
                "min": round(float(values.min()), 4),
                "max": round(float(values.max()), 4),
            }

record["within_site"] = {}
for system, base_key in MAIN.items():
    res = results.get(((*base_key, "call"), "ecotype"))
    if res is None:
        continue
    val_sites = sites[res["mask"]]
    for site in sorted(set(val_sites)):
        here = val_sites == site
        if len(set(res["y"][here])) >= 2:
            record["within_site"][f"{system}/{site}"] = {
                "clips": int(here.sum()),
                "auc": auc_of(res, here),
            }

record["differences"] = {}
for task in ("ecotype", "species"):
    call = {s: results.get(((*k, "call"), task)) for s, k in MAIN.items()}
    for a, b in (("A", "M"), ("A", "D"), ("D", "M"), ("M", "S"), ("D", "S")):
        if call[a] and call[b] and (d := difference(call[a], call[b], task)):
            record["differences"][f"{a}_minus_{b}/{task}"] = d
    for system, base_key in MAIN.items():
        removed = results.get(((*base_key, "removed"), task))
        if call[system] and removed and (d := difference(call[system], removed, task)):
            record["differences"][f"{system}/call_minus_removed/{task}"] = d
for system in ("M", "D"):
    protocol = results.get(((system, "protocol", "alone1", "call"), "ecotype"))
    for variant in ("level25", "none"):
        other = results.get(((system, variant, "alone1", "call"), "ecotype"))
        if protocol and other and (d := difference(other, protocol, "ecotype")):
            record["differences"][f"{system}/{variant}_minus_protocol/ecotype"] = d

record["site_leakage"] = {}
part = np.random.default_rng(0).choice(3, size=n, p=[0.6, 0.2, 0.2])
for system, base_key in MAIN.items():
    x = store.get((*base_key, "call"))
    if x is None:
        continue
    have = kept & (splits == "train") & ~np.isnan(x).any(axis=1)
    counts = pd.Series(sites[have]).value_counts()
    have &= np.isin(sites, counts[counts >= 30].index)
    fit_on, choose, score = have & (part == 0), have & (part == 1), have & (part == 2)
    if len(set(sites[fit_on])) < 2:
        continue
    probe = fit_probe(x[fit_on], sites[fit_on], x[choose], sites[choose])
    proba = probe.proba(x[score])
    record["site_leakage"][system] = {
        "sites": len(probe.classes),
        "balanced_accuracy": round(balanced_accuracy(sites[score], proba, probe.classes), 4),
        "chance": round(1 / len(probe.classes), 4),
    }


def mean_interval(frame, column):
    values = frame[["file", column]].replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return None
    per_file = values.groupby("file")[column].mean().to_numpy()
    rng = np.random.default_rng(0)
    draws = [
        per_file[rng.integers(0, per_file.size, per_file.size)].mean() for _ in range(RESAMPLES)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "clips": len(values),
        "files": int(per_file.size),
        "mean": round(float(per_file.mean()), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
        "median_clip": round(float(values[column].median()), 4),
    }


recon_frame = pd.DataFrame(recon)
record["reconstruction"] = {}
for (system, variant, k), group in recon_frame.groupby(["system", "variant", "levels"]):
    for column in [c for c in group.columns if c.startswith(("mel/", "si_sdr/"))]:
        record["reconstruction"][f"{system}/{variant}/{k}/{column}"] = mean_interval(group, column)
speech_frame = pd.DataFrame(speech).rename(columns={"utterance": "file"})
record["speech"] = {
    f"{system}/{column}": mean_interval(group, column)
    for system, group in speech_frame.groupby("system")
    for column in ("mel/common", "si_sdr/common")
}
record["seconds"] = round(time.time() - t0)
with open(os.path.join(OUT, "stage2a.json"), "w") as out:
    json.dump(record, out, indent=1)
print(
    json.dumps(
        {k: record[k] for k in ("checks", "chance", "within_site", "site_leakage")}, indent=1
    )
)
for key, value in record["scores"].items():
    if value:
        print(key, value["macro_auc"], value["clips"])
print(json.dumps(record["differences"], indent=1))
print(json.dumps(record["reconstruction"], indent=1))
print(json.dumps(record["speech"], indent=1))
