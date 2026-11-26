"""Signal exploration figures and run record, on a sample of train-site clips.

Usage (after extracting data/signal_sample with bioacoustic_codec.data.extract):
    uv run --with matplotlib python scripts/explore_signal.py
Writes docs/figures/signal_*.png and results/signal_exploration.json.
"""

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, spectrogram

from bioacoustic_codec.data.annotations import attach_objects, index_audio_objects, load_annotations
from bioacoustic_codec.signal.analysis import (
    dc_offset,
    event_windows,
    low_frequency_share,
    power_spectrum,
    snr_db,
    split_event_background,
)

SAMPLE = Path("data/signal_sample")
FIGS = Path("docs/figures")
BAND = (500.0, 8000.0)  # shared by every source rate (lowest Nyquist is 8 kHz)
NAMES = {
    "KW_SRKW": "Killer whale, SRKW",
    "KW_TKW": "Killer whale, TKW",
    "KW_NRKW": "Killer whale, NRKW",
    "KW_OKW": "Killer whale, OKW",
    "KW_SAR": "Killer whale, SAR",
    "HW": "Humpback whale",
    "AB": "Abiotic",
    "UndBio": "Undetermined biological",
}


def load(path: str) -> tuple[np.ndarray, int]:
    x, rate = sf.read(SAMPLE / path, dtype="float64")
    return x, int(rate)


def spec_db(x: np.ndarray, rate: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, t, s = spectrogram(x - x.mean(), fs=rate, nperseg=n, noverlap=n * 3 // 4, window="hann")
    return f, t, 10 * np.log10(s + 1e-16)


def show(ax, x, rate, top_hz, n=2048, bottom_hz=0.0):
    f, t, s = spec_db(x, rate, n)
    keep = (f >= bottom_hz) & (f <= top_hz)
    lo, hi = np.percentile(s[keep], [25, 99.8])
    ax.pcolormesh(t, f[keep] / 1000, s[keep], vmin=lo, vmax=hi, cmap="magma", rasterized=True)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (kHz)")


manifest = pd.read_csv(SAMPLE / "manifest.csv")
manifest = manifest[manifest.status.isin(["ok", "exists"])].reset_index(drop=True)
objects = json.loads(Path("data/objects.json").read_text())
annotations = attach_objects(
    load_annotations(Path("data/Annotations.csv")), index_audio_objects(objects)
)
annotations = annotations[annotations.Object.isin(set(manifest.Object))]

rows, background_psd = [], {}
for r in manifest.itertuples():
    x, rate = load(r.path)
    windows = event_windows(annotations, r.Object, r.start_s, r.duration_s)
    event, background = split_event_background(x, rate, windows)
    rows.append(
        {
            "label": r.label,
            "site": r.Dataset,
            "path": r.path,
            "source_rate": int(r.source_rate),
            "snr_db": snr_db(x, rate, windows, BAND),
            "event_s": round(event.size / rate, 2),
            "low_share": low_frequency_share(x, rate, BAND[0]),
            "dc": dc_offset(x),
        }
    )
    if background.size >= rate:
        f, p = power_spectrum(background, rate, 2048)
        p = np.where(f <= r.source_rate / 2, p, np.nan)  # nothing real above the source Nyquist
        background_psd.setdefault(r.Dataset, []).append(10 * np.log10(p + 1e-18))
d = pd.DataFrame(rows)
d["measurable"] = d.snr_db.notna()
d["detected"] = d.measurable & np.isfinite(d.snr_db.astype(float).fillna(-np.inf))
FIGS.mkdir(parents=True, exist_ok=True)

# 1. one clip per label: the one with the highest in-band SNR
best = (
    d[d.detected].sort_values("snr_db", ascending=False).groupby("label").head(1).set_index("label")
)
fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), constrained_layout=True)
for ax, label in zip(axes.ravel(), NAMES, strict=True):
    r = best.loc[label]
    x, rate = load(r.path)
    show(ax, x, rate, min(rate, r.source_rate) / 2)
    ax.set_title(
        f"{NAMES[label]}\n{r.site}, source {r.source_rate / 1000:g} kHz, {r.snr_db:.0f} dB",
        fontsize=9,
    )
fig.suptitle("Highest-SNR clip of each label in the train-site sample (5 s)")
fig.savefig(FIGS / "signal_spectrograms.png", dpi=85)
plt.close(fig)

# 2. a tonal call in detail, and a humpback clip at low frequency
kw = (
    d[d.detected & d.label.str.startswith("KW_") & (d.event_s >= 0.5)]
    .sort_values("snr_db")
    .iloc[-1]
)
x, rate = load(kw.path)
sos = butter(8, BAND[0], btype="highpass", fs=rate, output="sos")
y = sosfiltfilt(sos, x - x.mean())
fig = plt.figure(figsize=(15, 9), constrained_layout=True)
ax = fig.add_subplot(2, 3, 1)
t = np.arange(x.size) / rate
ax.plot(t, x, lw=0.3, color="#666", label="raw")
ax.plot(t, y, lw=0.3, color="#c2334d", label="high-pass 500 Hz")
ax.set_title("Waveform")
ax.set_xlabel("time (s)")
ax.legend(loc="upper right")
ax = fig.add_subplot(2, 3, 2)
for sig, colour, name in ((x, "#666", "raw"), (y, "#c2334d", "high-pass 500 Hz")):
    f, p = power_spectrum(sig, rate)
    ax.semilogx(f[1:], 10 * np.log10(p[1:] + 1e-18), color=colour, label=name)
ax.set_title("Mean spectrum")
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("dB / Hz")
ax.set_ylim(bottom=-140)
ax.grid(alpha=0.3, which="both")
ax.legend()
ax = fig.add_subplot(2, 3, 3)
show(ax, y, rate, 8000.0, n=2048)
ax.set_title("Spectrogram, 0 to 8 kHz: fundamental and harmonics")
f, ts, s = spec_db(y, rate, 2048)
keep = (f >= BAND[0]) & (f <= 8000)
floor = np.percentile(s[keep], 40)
ax = fig.add_subplot(2, 3, 4)
frames = range(0, len(ts), max(1, len(ts) // 60))
for k, i in enumerate(frames):
    line = np.clip(s[keep, i] - floor, 0, None)
    ax.fill_between(f[keep] / 1000, k * 1.5, k * 1.5 + line, color="white", zorder=300 - k)
    ax.plot(f[keep] / 1000, k * 1.5 + line, color="#1b3a5c", lw=0.5, zorder=300 - k)
ax.set_title("Waterfall: one spectrum every 80 ms, time goes up")
ax.set_xlabel("frequency (kHz)")
ax.set_yticks([])
ax = fig.add_subplot(2, 3, 5, projection="3d")
tt, ff = np.meshgrid(ts, f[keep] / 1000)
ax.plot_surface(
    tt, ff, np.clip(s[keep] - floor, 0, None), cmap="magma", rcount=100, ccount=140, linewidth=0
)
ax.set_xlabel("time (s)")
ax.set_ylabel("frequency (kHz)")
ax.set_zlabel("dB above floor")
ax.set_title("3D spectrogram")
ax.view_init(40, -65)
hw = d[d.detected & (d.label == "HW")].sort_values("snr_db").iloc[-1]
xh, rh = load(hw.path)
ax = fig.add_subplot(2, 3, 6)
show(ax, xh, rh, 3000.0, n=8192, bottom_hz=50.0)
ax.set_title(f"Humpback whale, 0 to 3 kHz ({hw.site})")
title = f"{NAMES[kw.label]} call in detail"
fig.suptitle(f"{title} ({kw.site}, source {kw.source_rate / 1000:g} kHz, {kw.snr_db:.0f} dB)")
fig.savefig(FIGS / "signal_call_detail.png", dpi=85)
plt.close(fig)

# 3. background spectrum per site
fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
sites = sorted(k for k, v in background_psd.items() if len(v) >= 5)
colours = plt.get_cmap("tab20")(np.linspace(0, 1, len(sites)))
f_axis, _ = power_spectrum(np.random.default_rng(0).standard_normal(48000), 48000, 2048)
for site, colour in zip(sites, colours, strict=True):
    ax.semilogx(
        f_axis[1:],
        np.nanmedian(np.array(background_psd[site]), axis=0)[1:],
        color=colour,
        lw=1.2,
        label=f"{site} ({len(background_psd[site])})",
    )
ax.set_xlabel("frequency (Hz)")
ax.set_ylabel("median background level (dB / Hz, uncalibrated)")
ax.set_title(
    "Background spectrum per train site (clips outside annotations; number of clips in brackets)"
)
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8, ncol=2)
fig.savefig(FIGS / "signal_site_background.png", dpi=85)
plt.close(fig)

# 4. SNR per label and low-frequency share per site
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
finite = d[d.detected]
a1.boxplot(
    [finite[finite.label == k].snr_db.astype(float) for k in NAMES],
    tick_labels=[k.replace("KW_", "") for k in NAMES],
    showfliers=False,
)
a1.set_ylabel(f"SNR of annotated events, {BAND[0] / 1000:g} to {BAND[1] / 1000:g} kHz (dB)")
a1.set_title("Signal-to-noise ratio per label (events louder than the background)")
a1.grid(alpha=0.3, axis="y")
share = d.groupby("site").low_share.median().sort_values()
a2.barh(share.index, share.to_numpy() * 100, color="#35618f")
a2.set_xlabel(f"median share of power below {BAND[0]:g} Hz (%)")
a2.set_title("Low-frequency power per site")
fig.savefig(FIGS / "signal_snr_lowfreq.png", dpi=85)
plt.close(fig)

per_label = {}
for label in NAMES:
    g = d[d.label == label]
    det = g[g.detected].snr_db.astype(float)
    per_label[label] = {
        "clips": len(g),
        "measurable": int(g.measurable.sum()),
        "louder_than_background": len(det),
        "snr_db_median": None if det.empty else round(float(det.median()), 1),
        "snr_db_q25": None if det.empty else round(float(det.quantile(0.25)), 1),
        "snr_db_q75": None if det.empty else round(float(det.quantile(0.75)), 1),
    }
per_site = {
    site: {
        "clips": len(g),
        "low_share_median": round(float(g.low_share.median()), 3),
        "dc_offset_abs_median": round(float(g.dc.abs().median()), 3),
        "source_rates": sorted(int(v) for v in g.source_rate.unique()),
    }
    for site, g in d.groupby("site")
}
commit = subprocess.run(
    ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
).stdout.strip()
record = {
    "run": "signal_exploration",
    "code_commit": commit,
    "sample": "data/signal_sample.csv: 40 train-site clips per label, seed 0, spread over sites",
    "clips": len(d),
    "band_hz": list(BAND),
    "per_label": per_label,
    "per_site": per_site,
    "low_share_median_all": round(float(d.low_share.median()), 3),
    "figure_clips": {
        "call_detail": kw.path,
        "humpback": hw.path,
        "spectrograms": best.path.to_dict(),
    },
}
Path("results/signal_exploration.json").write_text(json.dumps(record, indent=2) + "\n")
print(
    json.dumps(
        {"per_label": per_label, "low_share_median_all": record["low_share_median_all"]}, indent=1
    )
)
