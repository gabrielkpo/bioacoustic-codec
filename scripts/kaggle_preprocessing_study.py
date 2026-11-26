"""Study behind the preprocessing settings, on the train-site evaluation clips only.

1. In which frequency bands do annotated events add energy above their surroundings?
   This sets the high-pass cut-off: the highest candidate below every such band.
2. How do the level methods behave: how often the peak ceiling binds, and how even the
   background level is after normalisation, within a recording and between sites.

Runs on Kaggle (inputs: the dataset holding the package wheel, and the output of the
clip extraction). Local trial: STUDY_CLIPS=<dir with manifest.csv> STUDY_OUT=<dir>.
Writes preprocessing_study.json. The rules applied here are stated in docs/SIGNAL.md.
"""

import glob
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context

LOCAL = os.environ.get("STUDY_CLIPS")
OUT = os.environ.get("STUDY_OUT", "/kaggle/working")
if not LOCAL:
    src = os.path.dirname(glob.glob("/kaggle/input/**/COMMIT", recursive=True)[0])
    wheel = glob.glob(f"{src}/*.whl")[0]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", wheel])

import numpy as np
import pandas as pd
import soundfile as sf

from bioacoustic_codec.data.annotations import attach_objects, index_audio_objects, load_annotations
from bioacoustic_codec.data.remote import http_range, list_objects, object_url
from bioacoustic_codec.data.splits import label_column
from bioacoustic_codec.signal.analysis import (
    band_evidence,
    band_power,
    event_gain_db,
    event_windows,
    highest_cutoff_below_events,
    split_event_background,
)
from bioacoustic_codec.signal.preprocess import PreprocessConfig, level_gain, preprocess

RATE = 48000
CANDIDATES = (100.0, 200.0, 300.0, 500.0)  # Hz; the rule chooses among these
EDGES = np.unique(np.concatenate([np.geomspace(20.0, RATE / 2, 28), CANDIDATES, [0.0]]))
KILLER_WHALE = ("KW_NRKW", "KW_OKW", "KW_SAR", "KW_SRKW", "KW_TKW")
LEVELS = ("rms", "floor")
TARGETS_DB = (-20.0, -25.0, -30.0, -35.0, -40.0, -45.0, -50.0, -55.0)
# The level step exists to even out recorders. Where the peak ceiling reduces the gain,
# the clip is normalised by its loudest click instead, which defeats that purpose: the
# target is the highest one for which this happens in at most 5 % of the clips.
MAX_LIMITED = 0.05
CHECK_BAND = (500.0, 8000.0)  # band every recorder covers, used to judge the level methods
MIN_S = 0.2
LIMIT = int(os.environ.get("STUDY_LIMIT", "0"))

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
manifest = manifest[manifest.status.isin(["ok", "exists"]) & (manifest.split == "train")]
if LIMIT:
    manifest = manifest.groupby("label").head(LIMIT)
manifest = manifest.reset_index(drop=True)

annotations = attach_objects(load_annotations(ann_path), index_audio_objects(objects))
annotations = annotations[annotations.Object.isin(set(manifest.Object))].copy()
annotations["label"] = label_column(annotations)
BY_FILE = {obj: g for obj, g in annotations.groupby("Object")}
if not LOCAL:
    os.remove(ann_path)


def band_db(x):
    return float(10 * np.log10(band_power(x, RATE, CHECK_BAND, nperseg=1024)))


def one(row):
    x, rate = sf.read(os.path.join(ROOT, row["path"]), dtype="float64")
    assert rate == RATE, rate
    out = {"label": row["label"], "site": row["Dataset"], "file": row["Object"]}
    in_file = BY_FILE.get(row["Object"])
    if in_file is None or not np.any(x - x.mean()):
        return out
    everything = event_windows(in_file, row["Object"], row["start_s"], row["duration_s"])
    own = in_file[in_file.label == row["label"]]
    events = event_windows(own, row["Object"], row["start_s"], row["duration_s"])
    gains = event_gain_db(x, rate, events, everything, EDGES)
    if gains:
        covered = EDGES[1:] <= min(row["source_rate"], rate) / 2  # nothing real above it
        with np.errstate(all="ignore"):
            out["gain_db"] = np.where(covered, np.nanmean(gains, axis=0), np.nan)
    settings = {}
    for cutoff in (0.0, *CANDIDATES):
        y, _ = preprocess(x, rate, PreprocessConfig(highpass_hz=cutoff))
        _, background = split_event_background(y, rate, everything)
        if background.size < MIN_S * rate or not np.any(background):
            continue
        base = band_db(background)
        for method, targets in (("rms", TARGETS_DB), ("floor", TARGETS_DB), ("peak", (0.0,))):
            for target in targets:
                config = PreprocessConfig(highpass_hz=cutoff, level=method, target_db=target)
                gain, limited, silent = level_gain(y, rate, config)
                if silent:
                    continue
                name = f"{method}@{cutoff:g}Hz" + ("" if method == "peak" else f"@{target:g}dB")
                gain_db = float(20 * np.log10(gain))
                settings[name] = (gain_db, bool(limited), base + gain_db)
    out["settings"] = settings
    return out


t0 = time.time()
with get_context("fork").Pool(4) as pool:  # fork: workers share the loaded tables
    results = pool.map(one, manifest.to_dict("records"), chunksize=64)
print("clips processed", len(results), "in", round(time.time() - t0), "s", flush=True)

# ---- 1. bands that carry event energy, per label
lower, upper = EDGES[:-1], EDGES[1:]


def per_unit(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r["gain_db"])
    with np.errstate(all="ignore"):
        return np.array([np.nanmean(v, axis=0) for v in groups.values()])


bands = {}
for label in sorted({r["label"] for r in results}):
    rows = [r for r in results if r["label"] == label and "gain_db" in r]
    if not rows:
        bands[label] = {"clips": 0}
        continue
    by_file = per_unit(rows, "file")
    evidence = band_evidence(by_file)
    entry = {
        "clips": len(rows),
        "files": len(by_file),
        "sites": len({r["site"] for r in rows}),
        "cutoff_hz": highest_cutoff_below_events(evidence.carries_events, EDGES, CANDIDATES),
        "band_low_hz": [round(float(v), 1) for v in lower],
        "band_high_hz": [round(float(v), 1) for v in upper],
        "median_gain_db": [None if np.isnan(v) else round(float(v), 2) for v in evidence.median_db],
        "low_db": [None if np.isnan(v) else round(float(v), 2) for v in evidence.low_db],
        "high_db": [None if np.isnan(v) else round(float(v), 2) for v in evidence.high_db],
        "files_per_band": [int(v) for v in evidence.units],
        "carries_events": [bool(v) for v in evidence.carries_events],
    }
    by_site = per_unit(rows, "site")
    if len(by_site) >= 10:  # sensitivity: sites as the unit, where there are enough of them
        site_evidence = band_evidence(by_site)
        entry["cutoff_hz_by_site"] = highest_cutoff_below_events(
            site_evidence.carries_events, EDGES, CANDIDATES
        )
    bands[label] = entry


# A label takes part in the decision only if its events are seen in at least one band:
# with too few recordings no band is established, which says nothing about low frequencies.
def seen(label):
    return any(bands.get(label, {}).get("carries_events", []))


kw_cutoffs = {k: bands[k]["cutoff_hz"] for k in KILLER_WHALE if seen(k)}
undetermined = [k for k in KILLER_WHALE if not seen(k)]
values = list(kw_cutoffs.values())
chosen = None if (not values or None in values) else min(values)

# ---- 2. level methods
table = []
for r in results:
    for name, (gain_db, limited, background_db) in r.get("settings", {}).items():
        row = {"site": r["site"], "file": r["file"], "name": name, "gain_db": gain_db}
        table.append(row | {"limited": limited, "background_db": background_db})
g = pd.DataFrame(table)
counts = g[g.name == "peak@0Hz"].groupby("file").size()
several = set(counts[counts >= 3].index)
levels = {}
for name, gn in g.groupby("name"):
    within = gn[gn.file.isin(several)].groupby("file").background_db.std()
    levels[name] = {
        "clips": len(gn),
        "ceiling_reduced_gain_fraction": round(float(gn.limited.mean()), 4),
        "gain_db_median": round(float(gn.gain_db.median()), 1),
        "background_sd_within_file_db": round(float(within.median()), 2),
        "background_sd_between_sites_db": round(
            float(gn.groupby("site").background_db.median().std()), 2
        ),
    }

decision = {
    "cutoff_hz": chosen,
    "cutoff_per_killer_whale_label": kw_cutoffs,
    "killer_whale_labels_without_evidence": undetermined,
    "cutoff_humpback": bands.get("HW", {}).get("cutoff_hz") if seen("HW") else "no evidence",
}
if chosen is not None:
    best = {}
    for name, stats in levels.items():
        parts = name.split("@")
        if parts[1] != f"{chosen:g}Hz" or stats["ceiling_reduced_gain_fraction"] > MAX_LIMITED:
            continue
        target = float(parts[2][:-2]) if parts[0] != "peak" else 0.0
        if parts[0] not in best or target > best[parts[0]][0]:
            best[parts[0]] = (target, name, stats)
    compared = {name: stats for _, name, stats in best.values()}
    decision["level_compared"] = compared
    if compared:
        decision["level"] = min(compared, key=lambda n: compared[n]["background_sd_within_file_db"])

record = {
    "run": "preprocessing_study",
    "code_commit": "local trial" if LOCAL else open(f"{src}/COMMIT").read().strip(),
    "date": time.strftime("%Y-%m-%d"),
    "clips": len(results),
    "limit_per_label": LIMIT,
    "seconds": round(time.time() - t0),
    "settings": {
        "candidates_hz": CANDIDATES,
        "targets_db": TARGETS_DB,
        "max_limited": MAX_LIMITED,
        "check_band_hz": CHECK_BAND,
        "files_with_3_or_more_clips": len(several),
    },
    "bands": bands,
    "levels": levels,
    "decision": decision,
}
with open(os.path.join(OUT, "preprocessing_study.json"), "w") as out:
    json.dump(record, out, indent=1)
for label, e in bands.items():
    if e.get("clips"):
        first = next(
            (lo for lo, c in zip(e["band_low_hz"], e["carries_events"], strict=True) if c), None
        )
        print(
            label,
            "files",
            e["files"],
            "lowest band with events from",
            first,
            "Hz, cut-off",
            e["cutoff_hz"],
            e.get("cutoff_hz_by_site"),
        )
print(json.dumps(decision, indent=1))
