"""Site-level split and clip lists.

The split unit is the site (``Dataset`` column): every clip of a site goes to the
same split, so no recording file is shared between training and test. Some units share
a recording location or a recorder with another unit; ``docs/DATA.md`` lists them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bioacoustic_codec.data.annotations import ECOTYPES

SPLITS = ("train", "val", "test")


def label_column(df: pd.DataFrame) -> pd.Series:
    """One label per annotation: the ecotype for killer whales, else the species class."""
    eco = df["Ecotype"].where(df["Ecotype"].isin(ECOTYPES))
    label = df["ClassSpecies"].where(df["ClassSpecies"] != "KW", "KW_" + eco.fillna("unknown"))
    return label.astype(str)


@dataclass(frozen=True)
class SplitTargets:
    """Share of ecotype-labelled killer whale calls wanted in val and test."""

    val: float = 0.15
    test: float = 0.20
    trials: int = 20000
    seed: int = 0


def _score(assign: dict[str, str], counts: pd.DataFrame, t: SplitTargets) -> float:
    """Lower is better; infinite when a hard constraint fails."""
    split = pd.Series(assign)
    by_split = counts.groupby(split).sum()
    for eco in ECOTYPES:
        col = f"KW_{eco}"
        sites = int((counts[col] > 0).sum())
        values = by_split.reindex(list(SPLITS), fill_value=0)[col].to_numpy(dtype=float)
        present = {s for s, v in zip(SPLITS, values, strict=True) if v > 0}
        need = {"train", "test"} if sites < 3 else set(SPLITS)
        if sites >= 2 and not need <= present:
            return float("inf")
    eco_cols = [f"KW_{e}" for e in ECOTYPES]
    total = counts[eco_cols].to_numpy().sum()
    share = by_split[eco_cols].sum(axis=1) / total
    cost = abs(share.get("val", 0.0) - t.val) + abs(share.get("test", 0.0) - t.test)
    # keep each ecotype's val and test shares close to the global targets
    eco_share = by_split[eco_cols] / counts[eco_cols].sum()
    for name, target in (("val", t.val), ("test", t.test)):
        if name in eco_share.index:
            shares = eco_share.loc[name][counts[eco_cols].gt(0).sum() >= 3]
            cost += float(np.abs(shares.to_numpy(dtype=float) - target).mean()) * 0.5
    return float(cost)


def search_site_split(counts: pd.DataFrame, targets: SplitTargets | None = None) -> dict[str, str]:
    """Random search over site assignments. ``counts``: sites x labels (annotation counts).

    Hard constraint: every ecotype seen at 2 sites appears in train and test, and every
    ecotype seen at 3 sites or more appears in train, val and test.
    """
    t = targets or SplitTargets()
    rng = np.random.default_rng(t.seed)
    sites = list(counts.index)
    best: dict[str, str] = {}
    best_cost = float("inf")
    probs = [1 - t.val - t.test, t.val, t.test]
    for _ in range(t.trials):
        draw = rng.choice(len(SPLITS), size=len(sites), p=probs)
        assign = {s: SPLITS[i] for s, i in zip(sites, draw, strict=True)}
        cost = _score(assign, counts, t)
        if cost < best_cost:
            best, best_cost = assign, cost
    if not best:
        raise ValueError("no assignment satisfies the constraints")
    return best


def eval_clips(
    df: pd.DataFrame,
    assign: dict[str, str],
    clip_s: float = 5.0,
    cap_per_label_site: int = 400,
    seed: int = 0,
) -> pd.DataFrame:
    """Clips centred on annotations, capped per (label, site), without overlap within a file."""
    d = df.dropna(subset=["Object"]).copy()
    d["label"] = label_column(d)
    d = d[d["label"] != "KW_unknown"]
    d["centre"] = (d["FileBeginSec"] + d["FileEndSec"]) / 2
    d["split"] = d["Dataset"].map(assign)
    d = d.sample(frac=1.0, random_state=seed)
    kept: list[int] = []
    taken: dict[str, list[float]] = {}
    per_group: dict[tuple[str, str], int] = {}
    rows = zip(d["label"], d["Dataset"], d["Object"], d["centre"], strict=True)
    for position, (label, site, obj, centre) in enumerate(rows):
        key = (str(label), str(site))
        if per_group.get(key, 0) >= cap_per_label_site:
            continue
        centres = taken.setdefault(str(obj), [])
        c = float(centre)
        if any(abs(c - other) < clip_s for other in centres):
            continue
        centres.append(c)
        per_group[key] = per_group.get(key, 0) + 1
        kept.append(position)
    out = d.iloc[kept]
    out = out.assign(start_s=(out["centre"] - clip_s / 2).clip(lower=0.0), duration_s=clip_s)
    cols = ["split", "label", "Dataset", "Provider", "Object", "ObjectSize", "start_s"]
    return out[[*cols, "duration_s"]].sort_values(["split", "label", "Object", "start_s"])
