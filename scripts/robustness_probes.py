"""Robustness of the probe scores, on train and val sites only (test sites are not read).

Two measures of ecotype on unseen sites disagreed: a macro AUC pooled over the predictions
of probes trained with one site held out each time (about 0.55 for every system), and the
share of clips whose ecotype is the probe's first choice on the held-out site (about 0.50,
chance about 0.18). This run checks which one to trust and whether the conclusions hold:

1. why the two measures differ: the pooled AUC again, and the same AUC on scores turned
   into per-clip ranks of the classes, which removes the calibration of each fold's model;
2. per-clip measures (first choice, class-balanced accuracy, rank of the true class), with
   chance from 20 probes trained on permuted labels, and a probe that only sees the mean
   and spread of the log-mel vector (level, not call);
3. sites that share a location or a recorder held out together (protocol, section 5.3);
4. stability: every L2 strength, three 80 % subsamples of the training clips, without SAR;
5. ecotype within a single site (folds keep the clips of a recording together), and
   species on unseen sites.

Input: the stage 2a features (``stage2a_features.npz``). Writes ``robustness_probes.json``
after each part, so that a stopped run keeps what it finished. CPU only.
Local run: ROBUST_FEATURES=<dir with the archive>.
"""

import glob
import json
import os
import subprocess
import sys
import time

LOCAL = os.environ.get("ROBUST_FEATURES")
OUT = os.environ.get("ROBUST_OUT", "/kaggle/working")
if LOCAL:
    INPUT = LOCAL
    commit = "local trial"
else:
    src = os.path.dirname(glob.glob("/kaggle/input/**/COMMIT", recursive=True)[0])
    INPUT = os.path.dirname(glob.glob("/kaggle/input/**/stage2a_features.npz", recursive=True)[0])
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", glob.glob(f"{src}/*.whl")[0]]
    )
    commit = open(f"{src}/COMMIT").read().strip()

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from bioacoustic_codec.eval.probing import macro_auc

ECOTYPES = ("KW_NRKW", "KW_OKW", "KW_SAR", "KW_SRKW", "KW_TKW")
SPECIES = {"HW": "humpback", "AB": "abiotic", **dict.fromkeys(ECOTYPES, "killer_whale")}
STRENGTHS = (0.01, 0.1, 1.0, 10.0)
SHUFFLES = 20
RESAMPLES = 1000
# Train and val units that share a recording location or a recorder (docs/DATA.md).
SHARED = {"StrGeoS2": "StrGeoS", "StrGeoS1": "StrGeoS", "HE_67424266": "rec67424266"}
SHARED["RB_67424266"] = "rec67424266"
SYSTEMS = {
    "A": "A__protocol__l12__call",
    "S": "S__protocol__mel__call",
    "M1": "M__protocol__alone1__call",
    "M8": "M__protocol__cum8__call",
    "D1": "D__protocol__alone1__call",
    "D9": "D__protocol__cum9__call",
}
PATH = os.path.join(INPUT, "stage2a_features.npz")
t0 = time.time()
record = {"run": "robustness_probes", "code_commit": commit, "date": time.strftime("%Y-%m-%d")}


def save():
    record["seconds"] = round(time.time() - t0)
    with open(os.path.join(OUT, "robustness_probes.json"), "w") as out:
        json.dump(record, out, indent=1)


def load(system):
    """Features, labels, sites and files of the kept clips (dummy: log-mel mean and spread)."""
    a = np.load(PATH)
    key = SYSTEMS.get(system, SYSTEMS["S"])
    x = a[key].astype(np.float64)
    if system == "level":
        x = np.column_stack([x.mean(axis=1), x.std(axis=1)])
    ok = a["kept"] & ~np.isnan(x).any(axis=1)
    return x[ok], a["labels"][ok], a["sites"][ok], a["files"][ok]


def task_labels(labels, task):
    if task == "ecotype":
        return np.where(np.isin(labels, ECOTYPES), labels, "")
    if task == "ecotype_without_sar":
        return np.where(np.isin(labels, ECOTYPES) & (labels != "KW_SAR"), labels, "")
    return np.array([SPECIES.get(v, "") for v in labels])


def held_out(x, y, groups, c, shuffle=-1, subsample=-1):
    """Probe trained without each group in turn; class probabilities on the held-out clips."""
    classes = np.unique(y)
    proba = np.full((len(y), len(classes)), np.nan)
    rng = np.random.default_rng(max(shuffle, subsample, 0))
    for g in np.unique(groups):
        out = groups == g
        fit = np.flatnonzero(~out)
        if subsample >= 0:
            fit = rng.choice(fit, size=int(0.8 * fit.size), replace=False)
        y_fit = y[fit] if shuffle < 0 else rng.permutation(y[fit])
        if len(np.unique(y_fit)) < 2:
            continue
        scaler = StandardScaler().fit(x[fit])
        lr = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=0)
        lr.fit(scaler.transform(x[fit]), y_fit)
        columns = [int(np.flatnonzero(classes == k)[0]) for k in lr.classes_]
        proba[np.ix_(out, columns)] = lr.predict_proba(scaler.transform(x[out]))
    return classes, np.nan_to_num(proba, nan=0.0)


def measures(y, proba, classes, groups):
    """Per-clip and pooled measures, with intervals resampling held-out groups."""
    order = np.argsort(-proba, axis=1)
    truth = np.array([int(np.flatnonzero(classes == k)[0]) for k in y])
    rank = np.argmax(order == truth[:, None], axis=1) + 1
    ranks01 = np.argsort(np.argsort(proba, axis=1), axis=1) / (len(classes) - 1)

    def summary(idx):
        yy, rr = y[idx], rank[idx]
        recall = [np.mean(rr[yy == k] == 1) for k in classes if (yy == k).any()]
        out = {
            "first_choice": float(np.mean(rr == 1)),
            "balanced_accuracy": float(np.mean(recall)),
            "mean_rank": float(np.mean(rr)),
        }
        try:
            out["pooled_auc"] = macro_auc(yy, proba[idx], list(classes))
            out["pooled_auc_per_clip_ranks"] = macro_auc(yy, ranks01[idx], list(classes))
        except ValueError:
            pass
        return out

    point = summary(np.arange(len(y)))
    names = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in names}
    rng = np.random.default_rng(0)
    draws = [
        summary(np.concatenate([members[g] for g in rng.choice(names, size=names.size)]))
        for _ in range(RESAMPLES // 5)
    ]
    return {
        k: {
            "value": round(v, 4),
            "low": round(float(np.percentile([d[k] for d in draws if k in d], 2.5)), 4),
            "high": round(float(np.percentile([d[k] for d in draws if k in d], 97.5)), 4),
        }
        for k, v in point.items()
    }


def run(system, task, c, grouping="site", shuffle=-1, subsample=-1):
    x, labels, sites, _ = load(system)
    y = task_labels(labels, task)
    keep = y != ""
    x, y, sites = x[keep], y[keep], sites[keep]
    groups = np.array([SHARED.get(s, s) for s in sites]) if grouping == "location" else sites
    classes, proba = held_out(x, y, groups, c, shuffle, subsample)
    return {
        "system": system,
        "task": task,
        "strength": c,
        "grouping": grouping,
        "shuffle": shuffle,
        "subsample": subsample,
        "clips": len(y),
        "groups": len(np.unique(groups)),
        **measures(y, proba, classes, groups),
    }


def parallel(jobs):
    return Parallel(n_jobs=-1)(delayed(run)(*j) for j in jobs)


ALL = (*SYSTEMS, "level")

# 1 and 4: every system, task and strength, one site held out at a time
record["by_strength"] = parallel(
    [
        (s, t, c)
        for s in ALL
        for t in ("ecotype", "ecotype_without_sar", "species")
        for c in STRENGTHS
    ]
)
save()


def best(system, task):
    rows = [
        r
        for r in record["by_strength"]
        if r["system"] == system and r["task"] == task and "balanced_accuracy" in r
    ]
    return max(rows, key=lambda r: r["balanced_accuracy"]["value"])["strength"]


# 3: shared locations and recorders held out together
record["by_location"] = parallel([(s, "ecotype", best(s, "ecotype"), "location") for s in ALL])
save()

# 4: three 80 % subsamples of the training clips
record["subsamples"] = parallel(
    [(s, "ecotype", best(s, "ecotype"), "site", -1, k) for s in ALL for k in range(3)]
)
save()

# 2: chance, 20 permutations of the training labels, for the teacher, the floor and DAC
record["chance"] = parallel(
    [
        (s, "ecotype", best(s, "ecotype"), "site", k)
        for s in ("A", "S", "D1")
        for k in range(SHUFFLES)
    ]
)
save()


# 5: ecotype within a single site, folds by recording
def within(system, site, c):
    x, labels, sites, files = load(system)
    y = task_labels(labels, "ecotype")
    keep = (y != "") & (sites == site)
    x, y, files = x[keep], y[keep], files[keep]
    folds = GroupKFold(n_splits=min(5, len(np.unique(files))))
    groups = np.zeros(len(y), dtype=int)
    for k, (_, test_idx) in enumerate(folds.split(x, y, files)):
        groups[test_idx] = k
    classes, proba = held_out(x, y, groups.astype(str), c)
    return {
        "system": system,
        "site": site,
        "clips": len(y),
        **measures(y, proba, classes, files),
    }


a = np.load(PATH)
eco = np.isin(a["labels"], ECOTYPES) & a["kept"]
multi = [
    s
    for s in np.unique(a["sites"][eco])
    if len(np.unique(a["labels"][eco & (a["sites"] == s)])) > 1
]
record["within_site_sites"] = multi
record["within_site"] = Parallel(n_jobs=-1)(
    delayed(within)(s, site, best(s, "ecotype")) for s in ALL for site in multi
)
save()
print(json.dumps({k: record[k] for k in ("code_commit", "seconds", "within_site_sites")}))
