# Evaluation protocol

**State: frozen, version 1.3, 2026-11-27.** Stages 0 and 1 passed (section 8). Versions 1.1 to 1.3 add the preprocessing of section 3.1, change how frames are summarised for the probes (section 5.2) and revise the cut-off and the controls after stage 1; no codec had been measured when they were made. Any later change is logged at the bottom with its reason and the stage at which it was made.

## 1. Question

Can a neural audio codec, fine-tuned on unlabelled orca audio with a first codebook distilled from a bioacoustic encoder, keep more ecotype and species information in its tokens than off-the-shelf codecs, at equal bitrate?

## 2. Principles

1. **Staged.** The work goes through the stages of section 8 in order. Each stage has a gate; a failed gate stops the work and changes this protocol (logged) before going on.
2. **Cheap before expensive.** Everything that can fail without a GPU fails first: pipeline checks, floors and ceilings, off-the-shelf codecs. Paid training comes last, after a timed pilot.
3. **Test sites are looked at late and rarely.** Every choice (probe settings, teacher layer, loss weight, number of steps) is made on validation sites. Fine-tuned models are scored on test sites once, with everything fixed.
4. **One difference at a time.** Each comparison changes a single factor (section 4).
5. **Thresholds before numbers.** Section 7 says what counts as supported before any measurement.
6. **Negative results are results.** A hypothesis that fails is reported with its numbers, not reworded.

## 3. Data

- **Corpus:** NOAA DCLDE 2027 killer whale corpus, public bucket, CC-BY 4.0. Details in [DATA.md](DATA.md).
- **Split:** by site (`splits/sites.json`): 21 train, 4 val, 7 test. Test sites are never used for training, distillation or any choice.
- **Evaluation clips:** `splits/eval_clips.csv`, 5 s clips centred on annotations, stored at 48 kHz with their source sample rate. Probes are trained on the train-site clips, tuned on val-site clips, scored on test-site clips.
- **Training audio:** `splits/train_segments.csv.gz`, 10 s segments from train sites only, 96 h, placed where annotations indicate sound (labels are not given to the codec).
- **Speech control:** 200 utterances of LibriSpeech test-clean (CC-BY 4.0), drawn with seed 0, first 5 s of each.
- **Known limits, repeated with every result:** NRKW, OKW and SAR are each tested on a single site; SAR has no validation site and its sites hold no other ecotype. Ecotype results are given with and without SAR.

### 3.1 Preprocessing

Every clip goes through the same chain before any codec, encoder, probe feature or metric, and so does the training audio. The chain and the study behind its settings are described in [SIGNAL.md](SIGNAL.md); the settings were chosen on train sites by rules written beforehand.

1. Removal of the constant offset.
2. High-pass filter at **200 Hz**: Butterworth of order 4 applied forward and backward (no time shift), clip mirrored at both ends.
3. Level: gain that brings the background of the clip (25th percentile of the RMS of 50 ms frames) to **-45 dB** re full scale, reduced where needed so that no sample exceeds 0.7.

The chain is applied to the stored 48 kHz clip (`PreprocessConfig(highpass_hz=200, level="floor", target_db=-45)`, identifier `dc9b97ae7bfd`, written in every run record). Each system then receives that clip resampled to its own rate. No denoising, no setting per site.

Integrity measures taken on the source samples at extraction (saturation, held values, resolution, duration) accompany every clip. Clips without signal are excluded; for the other flags, the main results are given with and without the flagged clips.

The speech control is not hydrophone audio: its clips get the offset removal and an RMS level of -25 dB, without the high-pass filter.

## 4. Systems and comparisons

| Id | System | Bitrate |
|---|---|---|
| M | Mimi, off-the-shelf, 24 kHz, 12.5 Hz, 8 codebooks | about 1.1 kbit/s |
| D0 | DAC 44.1 kHz, off-the-shelf, about 86 Hz, 9 codebooks | about 0.86 kbit/s per codebook |
| D1 | D0 fine-tuned on orca audio, no teacher | same as D0 |
| D2 | D0 fine-tuned on the same audio, first codebook distilled from AVES | same as D0 |
| A | AVES encoder (not a codec) | upper reference for probing |
| S | log-mel spectrogram | lower reference for probing |

Each comparison isolates one factor:

| Comparison | Factor | Bitrate |
|---|---|---|
| D1 vs D0 | in-domain audio | identical |
| **D2 vs D1** (main result) | distillation | identical |
| D0, D1, D2 vs M | codec family | bracketed: M sits between DAC truncated to 1 codebook (0.86 kbit/s) and to 2 codebooks (1.72 kbit/s); both are reported |

D1 and D2 share the training audio, batch order seed, number of steps, optimiser settings and hardware. The only difference is the distillation loss. The final checkpoint is the last step, not a selected one.

**Sample rates and bands.** Each codec receives the preprocessed clip resampled to its own rate; the reference of a reconstruction score is that same resampled clip. Reconstruction is scored in two bands: the common band (0.2 to 12 kHz, all systems) and the high band (12 to 22 kHz, DAC variants only, on clips whose source rate is at least 44.1 kHz). The band below 200 Hz is empty in the reference by construction: before scoring, the 200 Hz high-pass is applied to both the reference and the codec output, so that noise a codec adds there does not enter the score.

## 5. Measurements

### 5.1 Reconstruction

Multi-scale mel distance (main metric) and SI-SDR between the input and its reconstruction, per band as defined above, on test-site clips. DAC variants are also scored when truncated to their first 1, 2, 4 and 9 codebooks.

### 5.2 Probing

- **Features.** Every system gives a sequence of frames. For a codec and a level *k*: the quantised vector of codebook *k* alone, and the sum of codebooks 1 to *k*. Reported for *k* = 1 (main), 2, 4 and all. Secondary, from stage 2b on: the continuous encoder output before quantisation, so that information lost by the encoder can be told apart from information lost by the quantisation (high before and low after points to the quantisation, low on both to the encoder). It tests no hypothesis. For A: the layer chosen in stage 1. For S: log-mel bands from 200 Hz, 50 frames per second.
- **Summary over time.** A clip lasts 5 s and its call often well under a second, so where frames are averaged decides what a probe measures. Two summaries, identical for every system:
  - *call* (main measure): mean of the frames whose centre falls inside the annotated call the clip was built around. A call shorter than 0.5 s gets a window widened to 0.5 s around its centre, kept inside the clip; no clip is dropped for being short.
  - *clip* (secondary): mean of all frames.

  The hypotheses of section 7 are tested on the *call* summary.
- **Probes.** (a) Logistic regression on standardised features, class-weighted. From stage 5 on, its L2 strength is chosen by leaving out one train or val site at a time (predictions on the held-out sites pooled, best macro AUC kept), and the probe is then fitted on all train and val clips. Stages 1 and 2 chose it on val sites alone, which rewards what separates those few sites, the recording site included. The robustness check of section 8 found that this choice moves the scores little (less than 0.02 on the share of correct first choices, for every system). (b) Attentive probe: one attention pooling layer over the frames of the call window and a linear layer, 3 seeds, the same site-held-out selection. It was planned for stage 2 and not run; it runs at stage 5, on frames kept by the final encoding.
- **Tasks.** Ecotype (5 classes, and 4 classes without SAR); species class (killer whale, humpback, abiotic; "undetermined biological" reported apart).
- **Metrics.** Macro one-vs-rest AUC (main) and balanced accuracy. From stage 5 on, the share of clips whose true class is the probe's first choice is reported beside them. When predictions made on several held-out sites are pooled, each by a different probe, the pooled AUC of shuffled-label probes is not 0.5 (0.37 to 0.38 on average in the robustness check); such a score is only read against its own shuffled-label range.

### 5.3 Controls

- **Chance:** the same probes with training labels shuffled, over 20 seeds. Chance is reported as the range of those 20 scores, not as a single value: with few sites, one shuffled probe can land far from 0.5.
- **Site leakage:** a probe predicting the site, trained and scored on a clip-level split inside train sites (the only use of a clip-level split). It says how much site identity each representation carries, which bounds how much of an ecotype score may come from the site.
- **Within one site:** the main scores are also given inside each site that holds two ecotypes or more. There the background is shared, so the site cannot separate the classes. From stage 5 on this score is computed at the sites where every ecotype is found in at least five recording files, with five folds that keep the clips of a file together and spread each ecotype over the folds; the macro AUC is averaged over those sites. An ecotype held in fewer files cannot be both learnt and scored. This score carries one of the two readings of H3 (section 7).
- **Level only** (from stage 5 on): the same probes on two numbers per clip, the mean and the spread of its log-mel vector over the call window, which hold the level and the tilt of the spectrum but not the shape of the call. A system that scores no higher than this feature has not been shown to read the call.
- **Without units that share a location or a recorder with train:** the main test results are also given without StrGeoN2, KB_67383303, KB_67424266 and RB_335826997, and validation results without StrGeoS1 (list and reasons in [DATA.md](DATA.md)).
- **Call removed:** each system also encodes, on its own, the longest stretch of the clip that is at least 0.2 s away from every annotation, when it lasts 1 s or more; the same probes are scored on the mean of its frames. A score close to that of the *call* summary means the task can be solved without the call. The audio is cut before encoding because several systems compute each frame from the whole input: selecting their frames afterwards does not remove the call (stage 1 showed it for A).
- **Speech:** reconstruction of the speech set by D0, D1 and D2.
- **Preprocessing:** checks on validation sites, made before test sites are scored. (a) Cut-off, done at stage 1: the rule was that the cut-off moves from 500 to 200 Hz if the one-vs-rest AUC of humpback whale with A is lower at 500 Hz by 0.03 or more, interval excluding 0; it was lower by 0.035 (interval 0.023 to 0.047), so the cut-off is 200 Hz. (b) Level: reconstruction and first-codebook ecotype probing of M and D0 at -45 dB, at -25 dB and without preprocessing; reported with the baseline. A change of level is made only by a logged amendment, on validation sites. For A, at 200 Hz, the level changes the ecotype score by 0.007 (interval -0.006 to 0.021) and the species score by 0.007 (interval 0.001 to 0.013): small, though the second interval excludes 0 (stage 1).

### 5.4 Uncertainty

- 95 % intervals by bootstrap over recording files, stratified by label, 1,000 resamples (2,000 were planned; every run so far used 1,000). Site-level bootstrap is not possible with three ecotypes on a single test site; intervals therefore describe variation between recordings, not between sites.
- Differences between two systems use a paired bootstrap (same resampled clips).
- Trained probes: mean over 3 seeds. Fine-tuned codecs: one training seed each (budget); this is a stated limit, and a second seed is the first item of section 9.

## 6. Distillation (system D2)

- **Teacher:** AVES (bio checkpoint), frozen, fed with audio resampled to 16 kHz; about 50 frames per second.
- **Target layer:** the layer with the best ecotype macro AUC on val sites in stage 1.
- **Student:** the output of DAC's first quantiser, passed through a linear projection to the teacher dimension, average-pooled in time to the teacher frame rate.
- **Loss:** cosine distance to the teacher frames, added to the unchanged DAC losses with a weight fixed in the pilot (stage 3) on val sites.
- **Stated differences from Mimi:** Mimi distils into a separate first quantiser placed beside the residual ones; here the first residual quantiser is distilled, to keep DAC's architecture and weights. The teacher only hears the band below 8 kHz.

## 7. Hypotheses and thresholds

Macro AUC differences are in absolute points on a 0 to 1 scale; all intervals are paired 95 % bootstrap intervals on test sites.

| Id | Statement | Supported if |
|---|---|---|
| H1 | Off-the-shelf codecs lose ecotype information in their first codebook compared with AVES | A minus M and A minus D0 (first codebook, ecotype, linear probe) are each at least 0.05, intervals excluding 0 |
| H2 | Fine-tuning on orca audio improves reconstruction in the high band | high-band mel distance of D1 is at least 10 % below D0, interval excluding 0 |
| H3 | Distillation puts more of what the teacher knows about the call in the first codebook, at identical bitrate | D2 minus D1 (first codebook, linear probe) is at least 0.03, interval excluding 0, on both readings below |
| H4 | Fine-tuning costs a bounded amount on speech | speech mel distance of D1 and D2 at most 20 % above D0 |

Outcomes: **supported**, **not supported** (interval excludes the threshold on the wrong side) or **inconclusive**. H3 is always reported together with the reconstruction cost of D2 against D1 in the common band, and with the result without SAR; if H3 holds only with SAR, it is reported as not robust.

H3 is read on two scores, since version 1.4: (a) ecotype inside the test sites that qualify for the within-site control of section 5.3, with the interval of that control (recording files resampled within each site and ecotype); (b) species on test sites. These are the two scores on which the robustness check of section 8 separates the teacher from the codecs. H3 is **supported** if both differences meet the threshold, **partly supported** if one does (the reading is named), and otherwise not supported or inconclusive by the rule above. The reading planned first, ecotype on test sites with a probe trained on other sites, is still computed and reported, as secondary: on train and val sites it does not separate any two systems, so a difference of 0.03 between D2 and D1 could not be seen on it.

## 8. Stages and gates

| Stage | Content | Data touched | Cost | Gate to pass |
|---|---|---|---|---|
| 0. Pipeline checks | Metrics give a perfect score on identical signals and degrade with added noise; a codec round trip runs on 80 clips; shuffled-label probes sit at chance; run records are written. No number is reported. | 80-clip sample | free | all checks pass; protocol frozen |
| 1. Floor and ceiling | Probes on S and A (all AVES layers), chance, site-leakage control, cut-off check of section 5.3 | train, val | free (CPU or free GPU) | on val sites, A beats S and chance on ecotype with intervals apart. Otherwise the cross-site task is not learnable as posed: stop and revise |
| 2. Off-the-shelf codecs | Level check and call-removed control of section 5.3 on val; then M and D0: reconstruction, probing per codebook, speech control; S and A scored on test | train, val, test | free GPU | H1 has an outcome. If codecs already match A, the question is void: stop and report |
| 3. Pilot | D1 and D2 trained a few hundred steps on about 10 h: losses decrease, distillation weight chosen, time per step measured | train, val | small share of the paid budget | projected cost of both full runs fits the budget. Otherwise steps or hours are cut equally for D1 and D2 |
| 4. Fine-tuning | Full D1, then full D2, same settings | train (val for monitoring) | most of the paid budget | both runs finish with the planned steps |
| 5. Final evaluation | D1 and D2 on test sites, once: reconstruction, probing, speech; H2, H3, H4 | test | free GPU | none: outcomes are reported as they are |
| 6. Extensions | section 9, in order, while budget remains | val, then test | remaining budget | |

**Stage 0 outcome (2026-11-26): passed.** Metrics and probes behave as required on constructed cases (unit tests in `tests/test_metrics.py` and `tests/test_probing.py`: identical signals, increasing noise, band isolation, quiet signals, separable classes, shuffled labels at chance). The round trip of 80 train-site clips through off-the-shelf Mimi and DAC ran without error: 8 codebooks at about 12.5 Hz with codes in 0..2047 for Mimi, 9 codebooks at about 86 Hz with codes in 0..1023 for DAC, finite outputs ([`results/stage0_roundtrip.json`](../results/stage0_roundtrip.json), script in `scripts/kaggle_stage0_roundtrip.py`). No reconstruction or probing number was recorded.

**Stage 2 outcome (2026-12-04): H1 inconclusive; the question is not void.** On test sites, scored once ([`results/stage2b.json`](../results/stage2b.json)), first codebook, call summary, ecotype: A 0.714, M 0.668, D0 0.558, S 0.531. A minus D0 is +0.156 (0.107 to 0.205): supported. A minus M is +0.046 (0.004 to 0.090): inconclusive, the interval holds the threshold. H1 needs both, so its outcome is inconclusive. Codecs do not match A, so the gate of stage 2 does not stop the project: D0, the codec to be fine-tuned, is far below the teacher. Controls: D0's call-removed score equals its call score (difference -0.006, -0.030 to 0.021), so its first codebook does not follow the call on test sites; on validation sites (stage 2a, [`results/stage2a.json`](../results/stage2a.json)) it had scored 0.709, which came from the recording site. Encoder output before quantisation (secondary): D0 0.595, M 0.645 for ecotype. The speech control behaves as expected (mel distance 0.19 for D0, 0.33 for M).

**Robustness check (2026-12-11, train and val sites only): the cross-site ecotype score does not separate the systems; species and within-site ecotype do.** Before any fine-tuned codec existed, the probes were scored on train and val sites by leaving one site out at a time (25 sites, 9,153 ecotype clips, 13,075 species clips; [`results/robustness_probes.json`](../results/robustness_probes.json), script `scripts/robustness_probes.py`). Test sites were not touched. Values below are shares of correct first choices; codecs are given with all their codebooks unless stated.

- *Stability.* For every system the ecotype score moves by less than 0.02 across the four L2 strengths, by 0.003 or less when sites that share a location are held out together (23 groups), and by 0.01 or less across three subsamples.
- *Ecotype, site held out.* A 0.51 (0.43 to 0.60), D0 0.52 (0.39 to 0.64), M 0.50 (0.40 to 0.59), S 0.47 (0.38 to 0.58), level only 0.36 (0.25 to 0.45); 20 shuffled-label probes give at most 0.21. Every system is above chance and none is apart from another. In balanced accuracy A (0.33) equals the level-only feature (0.33). The first codebook of M scores 0.36, like the level-only feature.
- *Species, site held out.* A 0.77 (0.75 to 0.80), M 0.61 (0.54 to 0.69), D0 0.47 (0.36 to 0.60), S 0.47 (0.38 to 0.61), level only 0.48 (0.34 to 0.65). A is apart from every other system; D0 and S are not apart from the level-only feature. Shuffled-label probes were not run for this task.
- *Ecotype inside one site.* The run scored 11 sites with plain folds of recording files. At two of them the rarer ecotype sits in a single file, so it is never both learnt and scored, and the pooled AUC is 0.50 for every system: those two sites say nothing. A second check ([`results/within_site_check.json`](../results/within_site_check.json), script `scripts/within_site_check.py`) keeps the 9 sites where every ecotype is found in at least five files and uses folds that spread each ecotype. Macro AUC, mean over sites: A 0.85, M 0.78, D0 0.76, S 0.76, first codebook of D0 0.72, level only 0.65. A minus the first codebook of D0 is +0.12 (0.08 to 0.19), paired interval; A is ahead at 8 sites of 9. A minus M is +0.07 (0.04 to 0.12). The level-only feature reaches 0.65, so part of every score comes from recording conditions that vary inside a site.

Consequences, logged as version 1.4: H3 is read on within-site ecotype and on species; the level-only control and the share of correct first choices are added; the L2 strength is chosen across held-out sites.

**Stage 1 outcome (2026-11-27): passed, with three revisions.** On validation sites, with the settings of version 1.2 ([`results/stage1.json`](../results/stage1.json), [`results/stage1b.json`](../results/stage1b.json)):

- Layer 12 of A has the best ecotype score and is the layer used from here on.
- Ecotype, *call* summary: A 0.723 (0.698 to 0.746); the 20 shuffled-label probes on A range from 0.46 to 0.55. A is above chance. S scores 0.606, inside the range of its own shuffled probes (0.32 to 0.69): for ecotype, S is not above chance and the floor is chance. Species: A 0.868, S 0.623, shuffled S up to 0.57.
- Inside single sites, A separates ecotypes: 0.68 at the site with three ecotypes, 0.90 at the site with two.
- Sites are predicted from either representation with a balanced accuracy of 0.79 to 0.87 against 0.06 by chance: both carry the site strongly.
- Averaging the frames of A away from annotations scored almost as high as the *call* summary (ecotype 0.679, species 0.866), whereas for S, whose frames are local, it fell to chance (0.515 and 0.481). The frames of A are computed from the whole clip, so this control did not isolate the background; it is replaced by the call-removed control.
- With the filter at 200 Hz instead of 500 Hz, A scores 0.739 for ecotype and 0.886 for species; the pre-registered rule on humpback whale is met. At 200 Hz, a level of -25 dB instead of -45 dB changes the ecotype score of A by 0.007 (interval -0.006 to 0.021).

The gate asked that A beat S and chance on ecotype with intervals apart: A is above both. The revisions are logged as version 1.3.

The paid budget is a small rented-GPU budget, fixed in advance, with a fifth kept as a reserve for a failed or interrupted run; the pilot must show that both full runs fit in it.

## 9. Extensions, in order

1. A second training seed for D1 and D2.
2. Distillation weight: one lower and one higher value.
3. A second teacher layer.
4. Sequence-level uses of the tokens (out of scope unless everything above is done).

Not measured, and named so that it is not mistaken for a comparison already made: a codec whose encoder is the teacher itself, that is AVES vectors quantised (k-means) and a decoder trained to turn those tokens back into audio, as done for speech with HuBERT tokens. It is the natural alternative to D2. It is expected to lose fidelity, because AVES is trained to discard what does not help recognition and reads audio at 16 kHz, so nothing above 8 kHz can come back; how much it loses on orca calls is not known. Without this baseline, a gain of D2 over D1 shows what distillation adds to DAC, not that D2 is the best way to get meaningful tokens.

## 10. Reproducibility

Every reported number comes from a versioned run record written by the code, never copied by hand. Records hold the code commit, the number of clips, the seeds and the date; the split files are versioned in the repository, so the commit identifies them. From stage 2b on, records also hold the SHA-256 of the split files, the model revisions and checksums (Mimi revision, DAC package version, AVES SHA-256) and the versions of the main libraries. Paid runs also record hardware, duration and cost. The scripts that produced the records are listed in [`scripts/README.md`](../scripts/README.md).

## 11. Limits known in advance

- Single-site test for three ecotypes; file-level, not site-level, intervals.
- Five validation and test units share a recording location or a recorder with a train unit (list in [DATA.md](DATA.md)); results are also given without them. Validation scores are also selection-biased: probe strengths and the encoder layer are chosen on the same validation sites they are scored on. Stage 1 showed that these intervals understate the uncertainty: one shuffled-label probe fell outside what they allow. Chance is therefore given as a range over seeds.
- The four validation sites describe the problem poorly: one site holds 58 % of the ecotype clips and two hold a single ecotype. Validation scores serve to make choices, not to state a level of performance.
- One training seed per fine-tuned codec.
- AVES was trained on public animal sound collections; an overlap with this corpus cannot be ruled out, which may favour A and D2.
- 29 % of the training audio comes from 16 or 24 kHz recordings and holds nothing above 12 kHz ([DATA.md](DATA.md)); this works against H2.
- The level given to the codecs is about 20 dB below the level they were trained on: the clicks of these recordings do not allow more without saturation. The level check of section 5.3 measures what this costs the off-the-shelf codecs.
- The 200 Hz filter keeps, in every killer whale clip, the band between 200 and 500 Hz where killer whale events add no measurable energy. SAR events could not be measured when the cut-off was studied (8 files at one train site).
- With a level per clip, every background is brought to the same level and the absolute level of a call carries no information.
- Probing measures what a simple reader can extract from tokens, not what the animals encode.
- Ecotype read on a site never heard does not separate the systems (robustness check, section 8). The ecotype reading of H3 is therefore made inside test sites, of which two hold several ecotypes (three at one, two at the other, the rarer with 22 clips): it says whether tokens tell ecotypes apart under one set of recording conditions, not whether that carries to another site.
- The two readings of H3 were chosen after seeing off-the-shelf systems on train and val sites, before any fine-tuned codec existed and without scoring test sites again.

## Change log

- Draft created, not yet frozen (2026-11-25).
- Draft (2026-11-26): split unit set to the site (the corpus `Dataset` column), after the inventory showed one deployment per site for the large sites.
- Draft v0.2 (2026-11-26): staged plan with gates, one-factor comparisons, bitrate bracketing against Mimi, probe features and controls, file-level bootstrap, distillation design, numeric thresholds, budget per stage.
- Draft v0.2 (2026-11-26): training audio set to the 96 h segment list built from annotated regions, instead of a 100 to 200 h target.
- Version 1.0, 2026-11-26: frozen after stage 0. Added the stage 0 outcome and the share of band-limited training audio to the known limits.
- Version 1.1, 2026-11-26, before stage 1: preprocessing added (section 3.1), after the signal exploration showed constant offsets larger than the signal at 13 of 21 train sites, a median of 74 % of the power below 500 Hz, and backgrounds tens of dB apart between sites. Settings chosen on 10,980 train-site clips (`results/preprocessing_study.json`): no measurable killer whale event energy below 500 Hz for the four ecotypes that can be measured; the highest level at which the peak ceiling binds in at most 5 % of clips. Reconstruction bands now start at 500 Hz with the filter applied to both signals; two checks on validation sites added (section 5.3); integrity flags added. No codec had been measured on real audio.
- Version 1.2, 2026-11-26, before stage 1: frames are summarised over the annotated call for the main measure instead of over the whole clip (kept as secondary), and a background-only control is added. Reason: with a mean over 5 s, most of the vector describes the background, which carries the signature of the site in the band of the calls; a gain could then come from the site and not from the call. Short calls get a window widened to 0.5 s, so that the system with the lowest frame rate (12.5 frames per second) averages at least 6 frames. No representation or codec had been measured.
- Version 1.3, 2026-11-27, after stage 1 and before any codec was measured: cut-off moved from 500 to 200 Hz by the rule written in version 1.1 (humpback whale AUC with A lower by 0.035 at 500 Hz); the level stays at -45 dB, which the study rule also gives at 200 Hz (3.6 % of clips limited by the ceiling). The *background* summary is dropped and replaced by a call-removed control, because frames of a model with context cannot be sorted into call and background after encoding. Chance is given over 20 shuffles. A within-site score is added. Reconstruction bands start at 200 Hz. Two limits added (intervals, validation sites).
- Version 1.3 (correction, 2026-11-27): the shared locations and recorders between splits are documented and a control without those units is added; the level effect at 200 Hz is stated with its interval; the budget is described without amounts. No rule of measurement changed.
- Version 1.3 (correction, 2026-11-27): the number of bootstrap resamples is stated as used (1,000), not as planned (2,000).
- Version 1.3 (addition, 2026-11-27, before stage 2b): a baseline built on the teacher's own tokens is named in section 9 as not measured. No rule of measurement changed.
- Version 1.3 (addition, 2026-11-27, before stage 2b): the continuous encoder output before quantisation is probed as a secondary feature from stage 2b on, on val and test sites. No hypothesis or threshold changed.
- Version 1.4, 2026-12-28, after stage 2 and before any fine-tuned codec exists. (1) H3 is read on ecotype inside test sites and on species, with the same threshold; the ecotype score across sites becomes secondary. (2) The L2 strength of the linear probe is chosen across held-out train and val sites, and the probe is fitted on train and val clips. (3) A level-only control and the share of correct first choices are added. (4) The attentive probe, planned for stage 2 and not run, is moved to stage 5. Reason: a check on train and val sites showed that the ecotype score across sites does not separate any two systems. Stage 0 to 2 results are kept as recorded; test sites are not scored again before stage 5.
