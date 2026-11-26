"""Figures of the preprocessing study, from results/preprocessing_study.json.

Usage: uv run --with matplotlib python scripts/plot_preprocessing_study.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

record = json.loads(Path("results/preprocessing_study.json").read_text())
names = {
    "KW_SRKW": "Killer whale, SRKW",
    "KW_TKW": "Killer whale, TKW",
    "KW_NRKW": "Killer whale, NRKW",
    "KW_OKW": "Killer whale, OKW",
    "HW": "Humpback whale",
}
cutoff = record["decision"]["cutoff_hz"]

fig, axes = plt.subplots(1, 5, figsize=(19, 4.2), sharey=True, constrained_layout=True)
for ax, (label, title) in zip(axes, names.items(), strict=True):
    e = record["bands"][label]
    rows = [
        (np.sqrt(max(lo, 10.0) * hi), m, lo_db, hi_db, c)
        for lo, hi, m, lo_db, hi_db, c in zip(
            e["band_low_hz"],
            e["band_high_hz"],
            e["median_gain_db"],
            e["low_db"],
            e["high_db"],
            e["carries_events"],
            strict=True,
        )
        if m is not None and hi <= 12000
    ]
    f, m, lo, hi, carries = (np.array(v) for v in zip(*rows, strict=True))
    ax.axhline(0, color="#888", lw=0.8)
    ax.axhline(1, color="#888", lw=0.8, ls=":")
    ax.fill_between(f, lo, hi, color="#35618f", alpha=0.25, linewidth=0)
    ax.plot(f, m, color="#35618f", lw=1.2)
    ax.plot(f[carries], m[carries], "o", color="#c2334d", ms=4, label="band with event energy")
    ax.axvline(cutoff, color="#c2334d", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlim(20, 12000)
    ax.set_title(f"{title}\n{e['files']} files, {e['sites']} sites", fontsize=10)
    ax.set_xlabel("frequency (Hz)")
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("level during events relative to\njust before and after (dB, median)")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle(
    f"Where annotated events add energy (train sites; band: 99 % interval; dashed: {cutoff:g} Hz)"
)
fig.savefig("docs/figures/preprocessing_bands.png", dpi=85)
plt.close(fig)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)
targets = record["settings"]["targets_db"]
for method, colour in (("rms", "#35618f"), ("floor", "#c2334d")):
    for cut, style in ((f"{cutoff:g}Hz", "-"), ("0Hz", ":")):
        rows = [record["levels"][f"{method}@{cut}@{t:g}dB"] for t in targets]
        label = f"{method}, {'no filter' if cut == '0Hz' else cut[:-2] + ' Hz high-pass'}"
        a1.plot(
            targets,
            [100 * r["ceiling_reduced_gain_fraction"] for r in rows],
            style,
            color=colour,
            label=label,
        )
        a2.plot(targets, [r["background_sd_between_sites_db"] for r in rows], style, color=colour)
        a3.plot(targets, [r["background_sd_within_file_db"] for r in rows], style, color=colour)
a1.axhline(100 * record["settings"]["max_limited"], color="#888", lw=0.8, ls="--")
a1.set_ylabel("clips where the peak ceiling reduces the gain (%)")
a2.set_ylabel("spread of the background level between sites (dB)")
a3.set_ylabel("spread of the background level within a file (dB)")
for ax in (a1, a2, a3):
    ax.set_xlabel("target level (dB re full scale)")
    ax.grid(alpha=0.3)
a1.legend(fontsize=8)
fig.suptitle("Level step: effect of the target on 10,253 train-site clips")
fig.savefig("docs/figures/preprocessing_levels.png", dpi=85)
plt.close(fig)
