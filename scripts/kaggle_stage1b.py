"""Stage 1, complementary run: how solid are the stage 1 scores?

Same inputs and features as kaggle_stage1.py (encoder layer fixed to the one chosen
there), with what the first run could not tell:
- the shuffled-label control repeated over 20 seeds, to know the real spread of chance;
- scores per validation site, and with each validation site left out in turn;
- the ecotype and species tasks at both cut-offs and both levels;
- a stricter background-only control (frames at least 1 s away from any annotation).
Writes stage1b.json and the pooled features (stage1b_features.npz). Test sites are not read.
"""

import glob
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

LOCAL = os.environ.get("STAGE1B_CLIPS")
OUT = os.environ.get("STAGE1B_OUT", "/kaggle/working")
LIMIT = int(os.environ.get("STAGE1B_LIMIT", "0"))
if not LOCAL:
    src = os.path.dirname(glob.glob("/kaggle/input/**/COMMIT", recursive=True)[0])
    wheel = glob.glob(f"{src}/*.whl")[0]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", wheel])

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from bioacoustic_codec.data.annotations import attach_objects, index_audio_objects, load_annotations
from bioacoustic_codec.data.remote import http_range, list_objects, object_url
from bioacoustic_codec.data.splits import label_column
from bioacoustic_codec.eval.features import log_mel_frames
from bioacoustic_codec.eval.pooling import call_window, frame_centres, pool
from bioacoustic_codec.eval.probing import (
    balanced_accuracy,
    fit_probe,
    fit_shuffled,
    interval,
    macro_auc,
    paired_difference,
)
from bioacoustic_codec.fetch import download_verified
from bioacoustic_codec.signal.analysis import event_windows
from bioacoustic_codec.signal.preprocess import PreprocessConfig, preprocess

RATE = 48000
AVES_RATE = 16000
AVES_URL = "https://storage.googleapis.com/esp-public-files/ported_aves/aves-base-bio.torchaudio"
AVES_SHA256 = {
    "pt": "7a7dfaff2ea0b617cae1d82d7831e766be2a9ac00e37962a26f0a1b285be2530",
    "config": "5c6ad4a9469bfa0f4ca705eed0cb814241048546833cbd291a32a6082ed96dc9",
}
MODES = ("call", "clip", "background", "far")
LAYER = 12  # chosen on val sites in the first run (results/stage1.json)
FAR_S = 1.0  # "far" summary: frames at least this far from every annotation
SHUFFLES = 20
# Preprocessing variants: the protocol's, the 200 Hz alternative of the cut-off check, and a
# higher level to see whether the encoder is sensitive to the level it is given.
VARIANTS = {
    # "protocol" is the setting of protocol version 1.2, in force when this was run
    "protocol": PreprocessConfig(highpass_hz=500, level="floor", target_db=-45),
    "cut200": PreprocessConfig(highpass_hz=200, level="floor", target_db=-45),
    "level25": PreprocessConfig(highpass_hz=500, level="floor", target_db=-25),
    "cut200_level25": PreprocessConfig(highpass_hz=200, level="floor", target_db=-25),
}
ECOTYPES = ("KW_NRKW", "KW_OKW", "KW_SAR", "KW_SRKW", "KW_TKW")
SPECIES = {"HW": "humpback", "AB": "abiotic", **dict.fromkeys(ECOTYPES, "killer_whale")}
RESAMPLES = 1000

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


def summarise(frames, clip_s, mode, call, annotated):
    if mode != "far":
        return pool(frames, clip_s, mode, call, annotated)
    t = frame_centres(len(frames), clip_s)
    keep = np.ones(len(frames), dtype=bool)
    for begin, end in annotated:
        keep &= (t < begin - FAR_S) | (t >= end + FAR_S)
    if keep.sum() * clip_s / len(frames) < 0.5:
        return None
    return np.asarray(frames, dtype=np.float64)[keep].mean(axis=0)


def prepare(row):
    """CPU part for one clip: windows, the preprocessed variants at 16 kHz, pooled log-mel."""
    out = {"index": row["index"], "clip_s": 0.0, "ok": False}
    try:
        x, rate = sf.read(os.path.join(ROOT, row["path"]), dtype="float64")
    except sf.LibsndfileError:  # an unreadable file is counted as unused, not fatal
        return out
    assert rate == RATE, rate
    clip_s = x.size / rate
    out["clip_s"] = clip_s
    in_file = BY_FILE.get(row["Object"])
    if in_file is None or x.size < rate // 2:
        return out
    everything = event_windows(in_file, row["Object"], row["start_s"], clip_s)
    own_rows = in_file[in_file.label == row["label"]]
    own = event_windows(own_rows, row["Object"], row["start_s"], clip_s)
    # the annotation the clip was built around: its centre minus 2.5 s, floored at 0, is start_s
    centres = ((own_rows.FileBeginSec + own_rows.FileEndSec) / 2).to_numpy(dtype=float)
    built = np.abs(np.clip(centres - row["duration_s"] / 2, 0.0, None) - row["start_s"]) < 2e-3
    target = float(centres[built][0] - row["start_s"]) if built.any() else None
    call = call_window(own, clip_s, target_s=target)
    out |= {"call": call, "annotated": everything, "waves": {}, "mel": {}}
    for name, config in VARIANTS.items():
        y, info = preprocess(x, rate, config)
        if info.silent:
            return out
        out["waves"][name] = resample_poly(y, 1, RATE // AVES_RATE).astype(np.float32)
        if "level25" not in name:  # a gain only shifts log-mel values: nothing to learn from it
            frames = log_mel_frames(y, rate, config.highpass_hz, 12000.0)
            out["mel"][name] = {m: summarise(frames, clip_s, m, call, everything) for m in MODES}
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
aves = load_aves(device)
rows = manifest.reset_index().to_dict("records")
n = len(rows)
store = {}  # (representation, variant, mode) -> (clips, dimensions) array, NaN where missing


def put(key, index, vector):
    if vector is None:
        return
    if key not in store:
        store[key] = np.full((n, vector.size), np.nan, dtype=np.float32)
    store[key][index] = vector


t0 = time.time()
kept = np.zeros(n, dtype=bool)
with get_context("fork").Pool(3) as workers:
    for done, item in enumerate(workers.imap(prepare, rows, chunksize=16)):
        if not item["ok"]:
            continue
        i = item["index"]
        kept[i] = True
        for variant, by_mode in item["mel"].items():
            for mode, vector in by_mode.items():
                put(("S", variant, mode), i, vector)
        for variant, wave in item["waves"].items():
            with torch.no_grad():
                layers, _ = aves.extract_features(torch.from_numpy(wave)[None].to(device))
            frames = layers[LAYER - 1][0].float().cpu().numpy()
            for mode in MODES:
                vector = summarise(frames, item["clip_s"], mode, item["call"], item["annotated"])
                put(("A", variant, mode), i, vector)
        if done % 500 == 0:
            print(done, "clips,", round(time.time() - t0), "s", flush=True)
print(
    "features done:", int(kept.sum()), "of", n, "clips in", round(time.time() - t0), "s", flush=True
)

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


def summary(result, with_interval=True):
    classes = result["probe"].classes

    def auc(y, p):
        return macro_auc(y, p, classes)

    entry = {
        "clips": len(result["y"]),
        "classes": list(classes),
        "strength": result["probe"].strength,
        "balanced_accuracy": round(balanced_accuracy(result["y"], result["proba"], classes), 4),
    }
    if with_interval:
        ci = interval(auc, result["y"], result["proba"], result["files"], resamples=RESAMPLES)
        entry["macro_auc"] = {
            "value": round(ci.value, 4),
            "low": round(ci.low, 4),
            "high": round(ci.high, 4),
        }
    else:
        entry["macro_auc"] = {"value": round(auc(result["y"], result["proba"]), 4)}
    return entry


def difference(a, b):
    """Paired difference of macro AUC between two probes scored on the same val clips."""
    both = a["mask"] & b["mask"]
    pa, pb = a["proba"][both[a["mask"]]], b["proba"][both[b["mask"]]]
    y, groups = task_y[both], files[both]
    classes = a["probe"].classes

    def auc(yy, pp):
        return macro_auc(yy, pp, classes)

    d = paired_difference(auc, y, pa, pb, groups, resamples=RESAMPLES)
    return {
        "clips": int(both.sum()),
        "value": round(d.value, 4),
        "low": round(d.low, 4),
        "high": round(d.high, 4),
    }


np.savez_compressed(
    os.path.join(OUT, "stage1b_features.npz"),
    labels=labels,
    splits=splits,
    files=files,
    sites=sites,
    kept=kept,
    **{"__".join(k): v.astype(np.float16) for k, v in store.items()},
)
record = {
    "run": "stage1b",
    "code_commit": "local trial" if LOCAL else open(f"{src}/COMMIT").read().strip(),
    "date": time.strftime("%Y-%m-%d"),
    "device": device,
    "layer": LAYER,
    "clips": {
        "listed": n,
        "used": int(kept.sum()),
        "per_split": meta[kept].split.value_counts().to_dict(),
    },
    "preprocessing": {k: v.ident for k, v in VARIANTS.items()},
    "limit_per_split_label": LIMIT,
}
TASKS = ("ecotype", "species")
REPS = ("S", "A")


def auc_of(result, keep=None):
    y, p = result["y"], result["proba"]
    if keep is not None:
        y, p = y[keep], p[keep]
    try:
        return round(macro_auc(y, p, result["probe"].classes), 4)
    except ValueError:
        return None


# ---- 1. every variant and summary, both tasks
grid = [
    (rep, variant, mode, task)
    for rep in REPS
    for variant in VARIANTS
    for mode in MODES
    for task in TASKS
    if (rep, variant, mode) in store
]
fits = Parallel(n_jobs=4)(delayed(run_probe)((r, v, m), t) for r, v, m, t in grid)
results = dict(zip(grid, fits, strict=True))
record["scores"] = {
    f"{r}/{v}/{m}/{t}": None if res is None else summary(res)
    for (r, v, m, t), res in results.items()
}

# ---- 2. chance: shuffled labels over many seeds
record["chance"] = {}
for rep in REPS:
    for task in TASKS:
        runs = Parallel(n_jobs=4)(
            delayed(run_probe)((rep, "protocol", "call"), task, True, seed)
            for seed in range(SHUFFLES)
        )
        values = np.array([auc_of(r) for r in runs if r is not None], dtype=float)
        record["chance"][f"{rep}/{task}"] = {
            "seeds": len(values),
            "mean": round(float(values.mean()), 4),
            "sd": round(float(values.std(ddof=1)), 4),
            "min": round(float(values.min()), 4),
            "max": round(float(values.max()), 4),
            "q025": round(float(np.quantile(values, 0.025)), 4),
            "q975": round(float(np.quantile(values, 0.975)), 4),
        }

# ---- 3. per validation site, and leaving each validation site out
record["per_site"] = {}
for rep in REPS:
    for task in TASKS:
        for mode in ("call", "background"):
            res = results.get((rep, "protocol", mode, task))
            if res is None:
                continue
            val_sites = sites[res["mask"]]
            entry = {}
            for site in sorted(set(val_sites)):
                here = val_sites == site
                counts = pd.Series(res["y"][here]).value_counts().to_dict()
                entry[site] = {
                    "clips": int(here.sum()),
                    "classes": {k: int(v) for k, v in counts.items()},
                    "auc_within_site": auc_of(res, here),
                    "auc_without_site": auc_of(res, ~here),
                }
            record["per_site"][f"{rep}/{task}/{mode}"] = entry

# ---- 4. paired differences that matter for the decisions
record["differences"] = {}


def paired(a_key, b_key, task, name):
    global task_y
    a, b = results.get((*a_key, task)), results.get((*b_key, task))
    if a and b and list(a["probe"].classes) == list(b["probe"].classes):
        task_y = task_labels(task)
        record["differences"][f"{name}/{task}"] = difference(a, b)


for task in TASKS:
    paired(("A", "protocol", "call"), ("S", "protocol", "call"), task, "A_minus_S")
    for rep in REPS:
        paired(
            (rep, "protocol", "call"),
            (rep, "protocol", "background"),
            task,
            f"{rep}/call_minus_background",
        )
        paired((rep, "protocol", "call"), (rep, "protocol", "far"), task, f"{rep}/call_minus_far")
        paired(
            (rep, "protocol", "call"), (rep, "cut200", "call"), task, f"{rep}/cut500_minus_cut200"
        )
    paired(("A", "level25", "call"), ("A", "protocol", "call"), task, "A/level25_minus_level45")
    paired(
        ("A", "cut200_level25", "call"),
        ("A", "cut200", "call"),
        task,
        "A/level25_minus_level45_at_200",
    )
    paired(
        ("A", "level25", "call"),
        ("A", "level25", "background"),
        task,
        "A/call_minus_background_at_level25",
    )

record["seconds"] = round(time.time() - t0)
with open(os.path.join(OUT, "stage1b.json"), "w") as out:
    json.dump(record, out, indent=1)
print(json.dumps(record["chance"], indent=1))
for key, value in record["scores"].items():
    if value:
        print(key, value["macro_auc"], value["clips"])
print(json.dumps(record["differences"], indent=1))
print(json.dumps(record["per_site"], indent=1))
