"""Ecotype inside single sites, on train and val sites only (test sites are not read).

The robustness run scored ecotype inside every site holding two ecotypes or more, with
plain grouped folds. At two sites the rarer ecotype sits in a single recording: it cannot
be both learnt and scored, and the pooled AUC is 0.50 for every system. This check keeps
the sites where every ecotype is found in at least five recordings, uses folds that keep
the clips of a recording together and spread each ecotype over the folds, and gives the
difference between the teacher and each other system as a macro AUC averaged over sites,
with a paired interval (recordings resampled within each site and ecotype).

Usage: python scripts/within_site_check.py <stage2a_features.npz> <out.json>. CPU only.
"""

import json
import sys
import warnings
from datetime import UTC, datetime

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from bioacoustic_codec.provenance import code_commit

warnings.filterwarnings("ignore")  # a rare ecotype can have fewer recordings than folds

MIN_FILES = 5
RESAMPLES = 1000
# feature key and L2 strength (the strengths of the robustness run)
SYSTEMS = {
    "A": ("A__protocol__l12__call", 0.01),
    "S": ("S__protocol__mel__call", 0.01),
    "M1": ("M__protocol__alone1__call", 1.0),
    "M8": ("M__protocol__cum8__call", 0.01),
    "D1": ("D__protocol__alone1__call", 0.01),
    "D9": ("D__protocol__cum9__call", 0.01),
    "level": ("S__protocol__mel__call", 0.01),
}

a = np.load(sys.argv[1])
labels, sites, files = a["labels"], a["sites"], a["files"]
eco = np.char.startswith(labels, "KW_") & a["kept"]


def features(system):
    x = a[SYSTEMS[system][0]].astype(np.float64)
    if system == "level":  # mean and spread of the log-mel vector: level, not call
        x = np.column_stack([x.mean(axis=1), x.std(axis=1)])
    return x


def macro_auc(y, proba, classes):
    return float(
        np.mean(
            [
                roc_auc_score(y == k, proba[:, i])
                for i, k in enumerate(classes)
                if 0 < (y == k).sum() < len(y)
            ]
        )
    )


kept_sites, dropped = [], []
for s in np.unique(sites[eco]):
    here = eco & (sites == s)
    found = np.unique(labels[here])
    if len(found) < 2:
        continue
    fewest = min(len(np.unique(files[here & (labels == k)])) for k in found)
    (kept_sites if fewest >= MIN_FILES else dropped).append(str(s))

index, proba = {}, {}
for s in kept_sites:
    idx = np.flatnonzero(eco & (sites == s))
    index[s] = idx
    y = labels[idx]
    classes = np.unique(y)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(idx, y, files[idx]))
    for system, (_, strength) in SYSTEMS.items():
        x = features(system)[idx]
        p = np.zeros((len(idx), len(classes)))
        for fit, held in folds:
            if len(np.unique(y[fit])) != len(classes):
                raise ValueError(f"a fold of {s} lacks an ecotype")
            scaler = StandardScaler().fit(x[fit])
            lr = LogisticRegression(C=strength, class_weight="balanced", max_iter=2000)
            lr.fit(scaler.transform(x[fit]), y[fit])
            p[held] = lr.predict_proba(scaler.transform(x[held]))
        proba[s, system] = p


def per_site(system, draw=None):
    out = []
    for s in kept_sites:
        y = labels[index[s]]
        i = np.arange(len(y)) if draw is None else draw[s]
        out.append(macro_auc(y[i], proba[s, system][i], np.unique(y)))
    return np.array(out)


rng = np.random.default_rng(0)
draws = []
for _ in range(RESAMPLES):
    draw = {}
    for s in kept_sites:
        y, f = labels[index[s]], files[index[s]]
        parts = []
        for k in np.unique(y):
            members = np.flatnonzero(y == k)
            names = np.unique(f[members])
            parts += [members[f[members] == n] for n in rng.choice(names, len(names))]
        draw[s] = np.concatenate(parts)
    draws.append(draw)

boot = {system: np.array([per_site(system, d).mean() for d in draws]) for system in SYSTEMS}


def interval(value, sample):
    low, high = np.percentile(sample, [2.5, 97.5])
    return {
        "value": round(float(value), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
    }


record = {
    "run": "within_site_check",
    "date": datetime.now(UTC).isoformat(timespec="seconds"),
    "code_commit": code_commit(),
    "splits_read": sorted({str(k) for k in np.unique(a["splits"])}),
    "min_recordings_per_ecotype": MIN_FILES,
    "resamples": RESAMPLES,
    "sites": kept_sites,
    "sites_dropped": dropped,
    "clips": int(sum(len(i) for i in index.values())),
    "macro_auc_per_site": {
        system: dict(zip(kept_sites, per_site(system).round(4).tolist(), strict=True))
        for system in SYSTEMS
    },
    "macro_auc_mean_over_sites": {
        system: interval(per_site(system).mean(), boot[system]) for system in SYSTEMS
    },
    "teacher_minus": {
        system: {
            **interval(per_site("A").mean() - per_site(system).mean(), boot["A"] - boot[system]),
            "sites_teacher_ahead": int((per_site("A") > per_site(system)).sum()),
        }
        for system in SYSTEMS
        if system != "A"
    },
}
with open(sys.argv[2], "w") as out:
    json.dump(record, out, indent=1)
    out.write("\n")
print(json.dumps({k: record[k] for k in ("sites", "sites_dropped", "clips", "teacher_minus")}))
