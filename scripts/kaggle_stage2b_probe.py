"""Stage 2b of the protocol, probing run: probes trained on train sites, strength chosen on
val sites, scored once on test sites.

Inputs: the outputs of the stage 2a encoding (quantised-code, AVES and log-mel features of
train and val clips) and of the stage 2b encoding (the same features of test clips, and the
encoder output before quantisation of every clip). Writes stage2b.json, with the outcome of
hypothesis H1 (protocol, section 7). CPU is enough. Local trial: STAGE2A_FEATURES and
STAGE2B_FEATURES pointing to the two folders.
"""

import glob
import json
import os
import subprocess
import sys
import time

LOCAL = os.environ.get("STAGE2B_FEATURES")
OUT = os.environ.get("STAGE2_OUT", "/kaggle/working")
if LOCAL:
    INPUT, INPUT_2A = LOCAL, os.environ["STAGE2A_FEATURES"]
else:
    src = os.path.dirname(glob.glob("/kaggle/input/**/COMMIT", recursive=True)[0])
    INPUT = os.path.dirname(glob.glob("/kaggle/input/**/stage2b_features.npz", recursive=True)[0])
    INPUT_2A = os.path.dirname(
        glob.glob("/kaggle/input/**/stage2a_features.npz", recursive=True)[0]
    )
    wheel = glob.glob(f"{src}/*.whl")[0]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", wheel])

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from bioacoustic_codec.eval.probing import (
    balanced_accuracy,
    fit_probe,
    fit_shuffled,
    interval,
    macro_auc,
    paired_difference,
)

ECOTYPES = ("KW_NRKW", "KW_OKW", "KW_SAR", "KW_SRKW", "KW_TKW")
SPECIES = {"HW": "humpback", "AB": "abiotic", **dict.fromkeys(ECOTYPES, "killer_whale")}
SHUFFLES = 20
RESAMPLES = 1000

t0 = time.time()
encode = json.load(open(os.path.join(INPUT, "stage2b_encode.json")))
archive = np.load(os.path.join(INPUT, "stage2b_features.npz"))
labels, splits = archive["labels"], archive["splits"]
files, sites, kept = archive["files"], archive["sites"], archive["kept"]
store = {
    tuple(name.split("__")): archive[name].astype(np.float32)
    for name in archive.files
    if "__" in name
}
# Train and val rows of the quantised codes, AVES and log-mel come from stage 2a. Both runs
# filter the same manifest the same way, so its train and val rows are those of stage 2a in
# the same order; checked on the recording of every row.
before = np.load(os.path.join(INPUT_2A, "stage2a_features.npz"))
seen = np.isin(splits, ["train", "val"])
if not np.array_equal(before["files"], files[seen]) or not np.array_equal(
    before["splits"], splits[seen]
):
    raise SystemExit("stage 2a and stage 2b rows do not line up")
for name in before.files:
    key = tuple(name.split("__"))
    if "__" not in name or key[1] != "protocol":
        continue
    old = before[name].astype(np.float32)
    if key not in store:
        store[key] = np.full((len(labels), old.shape[1]), np.nan, dtype=np.float32)
    store[key][seen] = old
n = len(labels)

# ---- probing


def task_labels(task):
    if task == "ecotype":
        return np.where(np.isin(labels, ECOTYPES), labels, "")
    if task == "ecotype_without_sar":
        return np.where(np.isin(labels, ECOTYPES) & (labels != "KW_SAR"), labels, "")
    if task == "species":
        return np.array([SPECIES.get(v, "") for v in labels])
    raise ValueError(task)


def run_probe(key, task, shuffled=False, seed=0):
    """Train on train sites, choose the strength on val sites, score on test sites."""
    x = store.get(key)
    if x is None:
        return None
    y = task_labels(task)
    have = kept & (y != "") & ~np.isnan(x).any(axis=1)
    tr, va, te = (have & (splits == s) for s in ("train", "val", "test"))
    if len(set(y[tr])) < 2 or len(set(y[va])) < 2 or len(set(y[te])) < 2:
        return None
    fit = fit_shuffled if shuffled else fit_probe
    probe = fit(x[tr], y[tr], x[va], y[va], seed=seed)
    return {"probe": probe, "proba": probe.proba(x[te]), "y": y[te], "files": files[te], "mask": te}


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
fits = Parallel(n_jobs=-1)(delayed(run_probe)(k, t) for k, t in grid)
results = dict(zip(grid, fits, strict=True))
record = encode | {
    "run": "stage2b",
    "probe_code_commit": "local trial" if LOCAL else open(f"{src}/COMMIT").read().strip(),
    "clips": {
        "listed": n,
        "used": int(kept.sum()),
        "per_split": pd.Series(splits[kept]).value_counts().to_dict(),
    },
    "scores": {
        "/".join(key) + "/" + task: None if r is None else summary(r)
        for (key, task), r in results.items()
    },
}
for drop in ("clips_listed", "seconds"):
    record.pop(drop, None)
record["encode_seconds"] = encode.get("seconds")

record["chance"] = {}
for system, base_key in MAIN.items():
    for task in ("ecotype", "species"):
        key = (*base_key, "call")
        runs = Parallel(n_jobs=-1)(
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
    for task in ("ecotype", "species"):
        pre = results.get(((system, "protocol", "pre", "call"), task))
        first = results.get(((system, "protocol", "alone1", "call"), task))
        if pre and first and (d := difference(pre, first, task)):
            record["differences"][f"{system}/pre_minus_alone1/{task}"] = d


def outcome(d, threshold):
    """Protocol section 7: supported, not supported, or inconclusive."""
    if d is None:
        return None
    if d["value"] >= threshold and d["low"] > 0:
        return "supported"
    if d["high"] < threshold:
        return "not supported"
    return "inconclusive"


h1 = {s: outcome(record["differences"].get(f"A_minus_{s}/ecotype"), 0.05) for s in ("M", "D")}
record["H1"] = h1 | {
    "outcome": "supported"
    if all(v == "supported" for v in h1.values())
    else "not supported"
    if any(v == "not supported" for v in h1.values())
    else "inconclusive"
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


recon_frame = pd.read_csv(os.path.join(INPUT, "stage2b_reconstruction.csv"))
record["reconstruction"] = {}
for (system, variant, k), group in recon_frame.groupby(["system", "variant", "levels"]):
    for column in [c for c in group.columns if c.startswith(("mel/", "si_sdr/"))]:
        record["reconstruction"][f"{system}/{variant}/{k}/{column}"] = mean_interval(group, column)
speech_path = os.path.join(INPUT, "stage2b_speech.csv")
record["speech"] = None
if os.path.exists(speech_path):
    speech_frame = pd.read_csv(speech_path).rename(columns={"utterance": "file"})
    record["speech"] = {
        f"{system}/{column}": mean_interval(group, column)
        for system, group in speech_frame.groupby("system")
        for column in ("mel/common", "si_sdr/common")
    }
record["probe_seconds"] = round(time.time() - t0)
with open(os.path.join(OUT, "stage2b.json"), "w") as out:
    json.dump(record, out, indent=1)
print(json.dumps({k: record.get(k) for k in ("checks", "chance", "within_site", "H1")}, indent=1))
for key, value in record["scores"].items():
    if value:
        print(key, value["macro_auc"], value["clips"])
print(json.dumps(record["differences"], indent=1))
print(json.dumps(record["reconstruction"], indent=1))
print(json.dumps(record["speech"], indent=1))
