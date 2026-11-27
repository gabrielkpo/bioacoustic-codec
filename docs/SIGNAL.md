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

## Preprocessing

The observations above call for three steps before any codec, encoder or metric: remove the constant offset, high-pass filter, bring clips to a common level. They are implemented in `bioacoustic_codec.signal.preprocess` and applied at load time, with the same settings for every site and every system; stored audio stays raw. This section records how the settings were chosen. The choice is made on train sites only, by rules written before looking at the full data; adopting it in the evaluation is a protocol change, logged in [PROTOCOL.md](PROTOCOL.md).

### What the literature and the corpus say

- Killer whale pulsed calls have pulse repetition rates "usually between 250 and 2000 Hz" and whistles lie mostly between 1.5 and 18 kHz; a reference deep-learning detector for killer whales keeps 500 Hz to 10 kHz ([Bergler et al. 2019](https://www.nature.com/articles/s41598-019-47335-w)). The corpus paper places the energy of pulsed calls from 0.5 kHz to above 40 kHz and that of clicks mostly between 20 and 100 kHz ([Palmer et al. 2025](https://www.nature.com/articles/s41597-025-05281-5)).
- Humpback whale social sounds have almost all their energy between 40 Hz and 2 kHz ([Dunlop 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4859862)): a high-pass of a few hundred hertz removes part of them.
- Two providers of the corpus ran their detectors behind a high-pass filter, at 800 Hz and at 2 kHz (dataset descriptions in the bucket). Annotated detections therefore favour energy above those frequencies.
- The corpus gives no end-to-end calibration. Nominal hydrophone sensitivities are given for two providers only, and one network states that its recorders are not calibrated. Levels cannot be converted to sound pressure across the corpus, hence a level step per clip.
- Known artefacts match what the spectrograms show: at one provider, continuous lines at 12.5 and 25 kHz from the power supply and clicks from a current profiler every 2 s; at another, audio that went through lossy compression before distribution (Palmer et al. 2025).
- Neural codecs are trained on audio normalised to a loudness of about -24 dB ([DAC paper](https://arxiv.org/abs/2306.06546)) or -16 dB (its public training configuration), far above the levels found suitable below.

### The filter

A Butterworth high-pass of order 4 applied forward and backward: no time shift, -6 dB at the cut-off, -48 dB at half the cut-off, less than 0.05 dB of loss from twice the cut-off. The clip is extended by its mirror image at both ends. Compared with filtering the whole recording, the output differs over about six periods of the cut-off at each end (12 ms at 500 Hz) and is identical elsewhere; this is checked against a filter that sees the context.

### Choosing the cut-off

*Question.* In which frequency bands do annotated events add energy above their surroundings?

*Measure.* For each event, the level of each band during the event relative to the same duration just before and after it, in dB; then the median over recording files, with a 99 % bootstrap interval. A band *carries events* when that median is at least 1 dB and its interval is above 0 dB.

A first formulation, "what share of the call energy lies below the cut-off", was abandoned: the low-frequency noise is tens of dB above the calls and drifts within a clip, so differences of power are dominated by that drift. Simulations with a known answer showed estimates anywhere between 0 and 0.9 when the truth was 0. The ratio per band used here recovers the truth in the same simulations (`tests/test_signal_analysis.py`).

*Rule.* Among 100, 200, 300 and 500 Hz, the highest cut-off below every band that carries killer whale events, for each ecotype taken separately. An ecotype whose events are established in no band does not take part.

![Where annotated events add energy](figures/preprocessing_bands.png)

*Result* ([`results/preprocessing_study.json`](../results/preprocessing_study.json), 10,980 train-site clips):

| Label | Files | Sites | Lowest band that carries events | Level below 500 Hz |
|---|---|---|---|---|
| SRKW | 476 | 12 | from 1.7 kHz | within 0.3 dB of 0, every interval includes 0 |
| TKW | 274 | 15 | from 1.3 kHz | same |
| NRKW | 130 | 1 | from 1.3 kHz | same |
| OKW | 75 | 4 | from 1.3 kHz | same |
| SAR | 8 | 1 | none established: too few files | not measurable |
| Humpback | 582 | 6 | none reaches 1 dB | 0.4 to 0.5 dB between 212 and 500 Hz, intervals above 0 |

The rule gives **500 Hz** for the four ecotypes that can be measured; with sites instead of files as the unit, SRKW and TKW give the same. Below 500 Hz, killer whale events add no measurable energy. Between 500 Hz and 1 kHz they add a little (0.1 to 0.4 dB), which the filter attenuates by 6 dB at 500 Hz and by about 1 dB at 650 Hz.

Humpback events are different: their energy is spread from about 200 Hz to 6 kHz at a low level (0.4 to 0.7 dB), and a 500 Hz cut-off removes the part between 200 and 500 Hz. The species task is affected to that extent. Keeping it would mean a cut-off at 200 Hz, and with it the noise between 200 and 500 Hz in every killer whale clip.

### Choosing the level step

Three references for the gain were compared: the RMS of the clip, the *floor* (25th percentile of the RMS of 50 ms frames, which follows the background and ignores clicks), and the peak. In every case the gain is reduced when a sample would exceed 0.7 of full scale, which leaves room for the increase of the peak when the clip is resampled to each system's rate.

*Rule.* Where that ceiling reduces the gain, the clip is levelled by its loudest click and the step no longer evens out recorders. The target is the highest one for which this happens in at most 5 % of clips; between methods, the one leaving the most even background level within a recording (in the 0.5 to 8 kHz band, a statistic none of the methods normalises directly).

![Level step](figures/preprocessing_levels.png)

*Result*, with the 500 Hz filter, on 10,253 clips:

| Reference | Target | Clips limited by the ceiling | Background spread within a file | Background spread between sites |
|---|---|---|---|---|
| floor | -45 dB | 4.8 % | 0.38 dB | 2.3 dB |
| RMS | -45 dB | 1.8 % | 0.53 dB | 1.4 dB |
| peak | (ceiling) | none | 2.8 dB | 9.4 dB |
| RMS, at -25 dB | -25 dB | 41 % | 1.7 dB | 8.0 dB |

The rule gives the **floor reference at -45 dB**. RMS at -45 dB is close, and better on two of the three columns; the difference within a file is 0.15 dB. Two things stand out more than that choice. At the level codecs are trained on (-25 dB), 41 % of clips are levelled by a click and sites stay 8 dB apart: the clicks of these recordings do not allow such a level. And without the high-pass filter the spread between sites stays between 5 and 7.4 dB whatever the target: the filter is what makes the level step work.

### Revision after stage 1: 200 Hz

The protocol attached a check to the 500 Hz choice: the species task, measured with the bioacoustic encoder on validation sites, at 500 Hz and at 200 Hz. Humpback whale was recognised less well at 500 Hz (AUC 0.889 against 0.924, a difference of 0.035 with an interval of 0.023 to 0.047), beyond the 0.03 written in advance. The cut-off is therefore **200 Hz**. The encoder also scores the same or better at 200 Hz for ecotype (0.739 against 0.723).

The level rule gives the same setting at 200 Hz: floor reference at -45 dB, with 3.6 % of clips limited by the ceiling and a spread of the background of 0.50 dB within a file and 2.6 dB between sites. What is said above about 500 Hz is the record of the first choice, kept as it was run; the filter keeps the same shape at 200 Hz (differences confined to about 30 ms at each end of a clip).

### How reconstruction is scored after the filter

Below the cut-off the reference is empty by construction. A codec that adds a faint hum there would dominate a spectral distance that includes that band (shown in `tests/test_metrics.py`). Reconstruction is therefore scored in bands that start at the cut-off (200 Hz since the revision), after applying the same high-pass to both the reference and the codec output.

### Limits of these choices

- The level is far below what the codecs were trained on (about 20 dB). Whether Mimi and DAC are sensitive to it is not known and has to be measured on validation sites before the baseline is read.
- With a level step per clip, the background of every clip is brought to the same level: a codec spends part of its bitrate on noise, and the absolute level of a call no longer carries information.
- SAR could not be measured (8 files at one train site). The 500 Hz cut-off is applied to it on the strength of the other ecotypes and of the literature.
- Annotated events are mostly detections with a low signal-to-noise ratio; the median level they add is 1 to 2.5 dB at best. "No measurable energy" below 500 Hz means less than about 0.3 dB, not none.
- The first and last 12 ms of a clip are not reliable after filtering.

## Integrity checks

`bioacoustic_codec.signal.quality` measures saturation (samples sitting on the extreme values), dropouts (held values) and resolution (spread of the signal in quantisation steps); it can also hash a clip to find duplicates, which no run has used so far. Resampling hides the first three (shown in `tests/test_quality.py`), so the extraction computes them on the source samples and writes them to its manifest.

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
