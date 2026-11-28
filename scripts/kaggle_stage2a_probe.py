"""Stage 2a, second part: probing on the features written by ``kaggle_stage2a.py``.

The encoding run (GPU) writes stage2a_features.npz, stage2a_reconstruction.csv,
stage2a_speech.csv and stage2a_encode.json; this run (CPU is enough) reads them and
writes stage2a.json. Splitting the work keeps each run well under the Kaggle session
limit, and the features survive whatever happens to the probing.

Inputs on Kaggle: the dataset holding the package wheel, and the output of the encoding
run. Local trial: STAGE2_FEATURES=<dir with the four files>.
"""

import glob
import json
import os
import subprocess
import sys
import time

LOCAL = os.environ.get("STAGE2_FEATURES")
OUT = os.environ.get("STAGE2_OUT", "/kaggle/working")
if LOCAL:
    INPUT = LOCAL
else:
    src = os.path.dirname(glob.glob("/kaggle/input/**/COMMIT", recursive=True)[0])
    INPUT = os.path.dirname(glob.glob("/kaggle/input/**/stage2a_features.npz", recursive=True)[0])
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
encode_path = os.path.join(INPUT, "stage2a_encode.json")
if os.path.exists(encode_path):
    encode = json.load(open(encode_path))
else:
    # The first full encoding run (script version 3) reached the session limit during its
    # probing: its features and reconstruction scores were kept, its encode record and
    # speech scores were never written. Its wheel commit is given beside the features.
    encode = {
        "code_commit": open(os.path.join(INPUT, "encode_commit.txt")).read().strip(),
        "encode_note": "encoding run cut at the Kaggle session limit during probing; "
        "features and reconstruction scores kept, checks and speech control not written; "
        "model pins are those of scripts/kaggle_stage2a.py at that commit",
    }
archive = np.load(os.path.join(INPUT, "stage2a_features.npz"))
labels, splits = archive["labels"], archive["splits"]
files, sites, kept = archive["files"], archive["sites"], archive["kept"]
store = {
    tuple(name.split("__")): archive[name].astype(np.float32)
    for name in archive.files
    if "__" in name
}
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
fits = Parallel(n_jobs=-1)(delayed(run_probe)(k, t) for k, t in grid)
results = dict(zip(grid, fits, strict=True))
record = encode | {
    "run": "stage2a",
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


recon_frame = pd.read_csv(os.path.join(INPUT, "stage2a_reconstruction.csv"))
record["reconstruction"] = {}
for (system, variant, k), group in recon_frame.groupby(["system", "variant", "levels"]):
    for column in [c for c in group.columns if c.startswith(("mel/", "si_sdr/"))]:
        record["reconstruction"][f"{system}/{variant}/{k}/{column}"] = mean_interval(group, column)
speech_path = os.path.join(INPUT, "stage2a_speech.csv")
record["speech"] = None
if os.path.exists(speech_path):
    speech_frame = pd.read_csv(speech_path).rename(columns={"utterance": "file"})
    record["speech"] = {
        f"{system}/{column}": mean_interval(group, column)
        for system, group in speech_frame.groupby("system")
        for column in ("mel/common", "si_sdr/common")
    }
record["probe_seconds"] = round(time.time() - t0)
with open(os.path.join(OUT, "stage2a.json"), "w") as out:
    json.dump(record, out, indent=1)
print(
    json.dumps(
        {k: record.get(k) for k in ("checks", "chance", "within_site", "site_leakage")}, indent=1
    )
)
for key, value in record["scores"].items():
    if value:
        print(key, value["macro_auc"], value["clips"])
print(json.dumps(record["differences"], indent=1))
print(json.dumps(record["reconstruction"], indent=1))
print(json.dumps(record["speech"], indent=1))
