# Signal exploration

A look at the recordings themselves, before any model. Everything here comes from a sample of **train sites only** (40 clips of 5 s per label, 320 clips, spread over the 21 train sites), so that nothing is learnt from validation or test sites. Figures and numbers are produced by [`scripts/explore_signal.py`](../scripts/explore_signal.py); the numbers are in [`results/signal_exploration.json`](../results/signal_exploration.json) and the measures are in `bioacoustic_codec.signal.analysis`.

Levels are uncalibrated: the corpus gives digital amplitudes, not sound pressure.

## What the sounds look like

![Highest-SNR clip of each label](figures/signal_spectrograms.png)

One clip per label, chosen by rule (highest signal-to-noise ratio in the sample), not by eye.

- **Tonal calls** of killer whales are stacks of parallel curves: a fundamental and its harmonics, mostly below 8 kHz.
- **Clicks** are vertical lines: very short broadband pulses that reach the top of the plot and beyond.
- **Backgrounds** are horizontal bands and a low-frequency haze, different at each site.

![A call in detail](figures/signal_call_detail.png)

A single killer whale call in several views. The raw waveform does not sit on zero and is dominated by slow fluctuations; after a 500 Hz high-pass filter the call stands out. In the spectrum, the low-frequency part is 15 to 20 dB above the band where the call is. The spectrogram between 0 and 8 kHz shows the fundamental near 1 kHz and its harmonics moving together. The waterfall and 3D views show the same data as stacked spectra and as a surface. The last panel is a humpback whale clip between 0 and 3 kHz, where its song sits.

## Three measurements

![SNR per label, low-frequency share per site](figures/signal_snr_lowfreq.png)

**1. Most of the power is below 500 Hz.** The median clip has 74 % of its power below 500 Hz, and the share ranges from under 10 % to 98 % depending on the site. Calls are above that. A reconstruction score computed on the raw signal would mostly rate how well a codec keeps low-frequency noise.

**2. Annotated events are barely louder than the background.** The signal-to-noise ratio compares the power during annotated events with the rest of the clip, between 0.5 and 8 kHz (the band every recorder covers), after subtracting the background. Its median is between -8 and +1 dB depending on the label, for the events that are louder than the background at all (253 of 291 measurable clips). This ratio is taken over the whole band and the whole annotation, so a narrow, short call scores low even when it is clearly visible; it is a relative indication, not a detection threshold.

![Background spectrum per site](figures/signal_site_background.png)

**3. Every site has its own background.** The median background spectra differ by up to 50 dB in level (recorder gains are not calibrated) and in shape: a hump near 2 to 3 kHz at two sites, narrow lines above 12 kHz at another, a cut-off at 8 or 12 kHz where the recorder samples at 16 or 24 kHz. A classifier can tell sites apart from the background alone, without any animal sound.

## Consequences for the project

- **Level and offset.** Recordings differ by tens of dB in level, and the constant offset is larger than the fluctuations themselves at 13 of the 21 train sites (median offset between 1.6 and 209 times the standard deviation of the clip). Clips need the offset removed and a level normalisation before being given to a codec, otherwise quiet sites are measured near the numerical floor.
- **Low-frequency noise.** Reconstruction metrics and training losses should not be dominated by the band below the calls. A high-pass filter, or metrics restricted to a band, are the two options.
- **Site leakage is real.** This supports the site-level split and the site-leakage control of the protocol, and it is why results for an ecotype recorded at very few sites must be read with care.
- **Calls and clicks are different problems.** Tonal calls need frequency resolution below 8 kHz; clicks need time resolution and bandwidth. Results should be read with that in mind.

None of these observations is a result about codecs. Any change they motivate in the evaluation is made in [PROTOCOL.md](PROTOCOL.md) and logged there.

## Limits

- 320 clips, 40 per label; several sites contribute fewer than 5 clips and are left out of the per-site spectra.
- Clips are stored at 48 kHz; spectra are cut at each recording's own Nyquist frequency.
- The clips used here are stored as 16-bit files. Some sources are 24-bit and very quiet (for example `BarkleyCanyon`, whose clips span only a few 16-bit steps), so part of their resolution is lost in this sample; their background spectra include that quantisation noise.
- The interpretation of shapes (calls, clicks, machinery) is visual and has not been checked against the annotators' notes.

## Reproduce

```
uv run python -m bioacoustic_codec.data.extract --clips data/signal_sample.csv --out data/signal_sample
uv run --with matplotlib python scripts/explore_signal.py
```

`data/signal_sample.csv` is the first 40 train-split rows per label of `splits/eval_clips.csv` after a seeded shuffle (seed 0), taken in turn across sites.
