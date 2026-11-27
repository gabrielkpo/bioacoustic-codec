"""Stage 1 of the protocol: floor (log-mel), ceiling (AVES) and controls, on train and val sites.

Runs on Kaggle with a GPU (inputs: the dataset holding the package wheel, and the output
of the clip extraction). Local trial: STAGE1_CLIPS=<dir with manifest.csv> STAGE1_OUT=<dir>.
Writes stage1.json. Test sites are not read.
"""

import glob
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

LOCAL = os.environ.get("STAGE1_CLIPS")
OUT = os.environ.get("STAGE1_OUT", "/kaggle/working")
LIMIT = int(os.environ.get("STAGE1_LIMIT", "0"))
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
from bioacoustic_codec.eval.pooling import call_window, pool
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
MODES = ("call", "clip", "background")
# Preprocessing variants: the protocol's, the 200 Hz alternative of the cut-off check, and a
# higher level to see whether the encoder is sensitive to the level it is given.
VARIANTS = {
    # "protocol" is the setting of protocol version 1.2, in force when this was run
    "protocol": PreprocessConfig(highpass_hz=500, level="floor", target_db=-45),
    "cut200": PreprocessConfig(highpass_hz=200, level="floor", target_db=-45),
    "level25": PreprocessConfig(highpass_hz=500, level="floor", target_db=-25),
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
        if name != "level25":  # a gain only shifts log-mel values: nothing to learn from it
            frames = log_mel_frames(y, rate, config.highpass_hz, 12000.0)
            out["mel"][name] = {m: pool(frames, clip_s, m, call, everything) for m in MODES}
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
            modes = MODES if variant == "protocol" else ("call",)
            for k, layer in enumerate(layers, start=1):
                frames = layer[0].float().cpu().numpy()
                for mode in modes:
                    vector = pool(frames, item["clip_s"], mode, item["call"], item["annotated"])
                    put((f"A{k}", variant, mode), i, vector)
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


record = {
    "run": "stage1",
    "code_commit": "local trial" if LOCAL else open(f"{src}/COMMIT").read().strip(),
    "date": time.strftime("%Y-%m-%d"),
    "device": device,
    "clips": {
        "listed": n,
        "used": int(kept.sum()),
        "per_split": meta[kept].split.value_counts().to_dict(),
    },
    "preprocessing": {k: v.ident for k, v in VARIANTS.items()},
    "limit_per_split_label": LIMIT,
}

# ---- 1. layer of the encoder: best ecotype macro AUC on val sites, call summary
layer_fits = Parallel(n_jobs=4)(
    delayed(run_probe)((f"A{k}", "protocol", "call"), "ecotype") for k in range(1, 13)
)
record["layers"] = {
    f"A{k}": None if r is None else round(r["probe"].val_auc, 4)
    for k, r in zip(range(1, 13), layer_fits, strict=True)
}
scored = {k: v for k, v in record["layers"].items() if v is not None}
best = max(scored, key=scored.get)
record["layer_chosen"] = best
print("layers", record["layers"], "chosen", best, flush=True)

# ---- 2. floor, ceiling and controls on the three summaries
jobs = [
    (rep, task, mode, shuffled)
    for rep in ("S", best)
    for task in ("ecotype", "ecotype_without_sar", "species")
    for mode in MODES
    for shuffled in (False, True)
    if not (shuffled and mode != "call")
]
fits = Parallel(n_jobs=4)(
    delayed(run_probe)((rep, "protocol", mode), task, shuffled)
    for rep, task, mode, shuffled in jobs
)
results = dict(zip(jobs, fits, strict=True))
record["probes"] = {}
for (rep, task, mode, shuffled), r in results.items():
    name = "A" if rep == best else "S"
    key = f"{name}/{task}/{mode}" + ("/shuffled" if shuffled else "")
    record["probes"][key] = None if r is None else summary(r)

record["differences"] = {}
for task in ("ecotype", "ecotype_without_sar", "species"):
    task_y = task_labels(task)
    a, s = results[(best, task, "call", False)], results[("S", task, "call", False)]
    if a and s:
        record["differences"][f"A_minus_S/{task}/call"] = difference(a, s)
    for rep, name in ((best, "A"), ("S", "S")):
        call, background = (
            results[(rep, task, "call", False)],
            results[(rep, task, "background", False)],
        )
        if call and background:
            record["differences"][f"{name}/call_minus_background/{task}"] = difference(
                call, background
            )
        call, clip = results[(rep, task, "call", False)], results[(rep, task, "clip", False)]
        if call and clip:
            record["differences"][f"{name}/call_minus_clip/{task}"] = difference(call, clip)

# ---- 3. site leakage: predict the site from a clip-level split inside train sites
rng = np.random.default_rng(0)
part = rng.choice(3, size=n, p=[0.6, 0.2, 0.2])  # fit, choose the strength, score
record["site_leakage"] = {}
for rep, name in ((best, "A"), ("S", "S")):
    for mode in MODES:
        x = store.get((rep, "protocol", mode))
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
        record["site_leakage"][f"{name}/{mode}"] = {
            "sites": len(probe.classes),
            "clips": int(score.sum()),
            "macro_auc": round(macro_auc(sites[score], proba, probe.classes), 4),
            "balanced_accuracy": round(balanced_accuracy(sites[score], proba, probe.classes), 4),
            "chance_balanced_accuracy": round(1 / len(probe.classes), 4),
        }

# ---- 4. checks of the preprocessing (protocol, section 5.3)
record["checks"] = {}
task_y = task_labels("species")
for rep, name in ((best, "A"), ("S", "S")):
    at500 = results[(rep, "species", "call", False)]
    at200 = run_probe((rep, "cut200", "call"), "species")
    if not (at500 and at200):
        continue
    both = at500["mask"] & at200["mask"]
    y, groups = task_y[both], files[both]
    p500, p200 = at500["proba"][both[at500["mask"]]], at200["proba"][both[at200["mask"]]]
    column = list(at500["probe"].classes).index("humpback")
    assert list(at200["probe"].classes) == list(at500["probe"].classes)

    def humpback(yy, pp, column=column):
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(yy == "humpback", pp[:, column]))

    d = paired_difference(humpback, y, p500, p200, groups, resamples=RESAMPLES)
    record["checks"][f"cutoff/{name}/humpback_auc_500_minus_200"] = {
        "at_500": round(humpback(y, p500), 4),
        "at_200": round(humpback(y, p200), 4),
        "difference": {
            "value": round(d.value, 4),
            "low": round(d.low, 4),
            "high": round(d.high, 4),
        },
    }
entry = record["checks"].get("cutoff/A/humpback_auc_500_minus_200")
if entry:
    d = entry["difference"]
    record["checks"]["cutoff/revert_to_200"] = bool(d["value"] <= -0.03 and d["high"] < 0)

task_y = task_labels("ecotype")
low, high = (
    results[(best, "ecotype", "call", False)],
    run_probe((best, "level25", "call"), "ecotype"),
)
if low and high:
    record["checks"]["level/A/ecotype_auc_minus25_minus_minus45"] = difference(high, low)

# ---- 5. gate of stage 1: on val sites, A beats S and chance on ecotype, intervals apart
a = record["probes"].get("A/ecotype/call")
s = record["probes"].get("S/ecotype/call")
chance = record["probes"].get("A/ecotype/call/shuffled")
if a and s and chance:
    record["gate"] = {
        "A_above_S": bool(a["macro_auc"]["low"] > s["macro_auc"]["high"]),
        "A_above_chance": bool(a["macro_auc"]["low"] > chance["macro_auc"]["high"]),
    }
    record["gate"]["passed"] = all(record["gate"].values())
record["seconds"] = round(time.time() - t0)
with open(os.path.join(OUT, "stage1.json"), "w") as out:
    json.dump(record, out, indent=1)
print(
    json.dumps(
        {k: record.get(k) for k in ("layer_chosen", "gate", "checks", "site_leakage")}, indent=1
    )
)
for key, value in record["probes"].items():
    if value:
        print(key, value["macro_auc"], value["balanced_accuracy"])
print(json.dumps(record["differences"], indent=1))
