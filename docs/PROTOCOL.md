# Evaluation protocol

**State: frozen, version 1.0, 2026-11-26.** Stage 0 passed (section 8). Any later change is logged at the bottom with its reason and the stage at which it was made.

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

**Sample rates.** Each codec receives the clip resampled to its own rate. Reconstruction is scored in two bands: the common band (0 to 12 kHz, all systems) and the high band (12 to 22 kHz, DAC variants only, on clips whose source rate is at least 44.1 kHz).

## 5. Measurements

### 5.1 Reconstruction

Multi-scale mel distance (main metric) and SI-SDR between the input and its reconstruction, per band as defined above, on test-site clips. DAC variants are also scored when truncated to their first 1, 2, 4 and 9 codebooks.

### 5.2 Probing

- **Features.** For a codec and a level *k*: the quantised vector of codebook *k* alone, and the sum of codebooks 1 to *k*, averaged over time. Reported for *k* = 1 (main), 2, 4 and all. For A: the layer chosen in stage 1. For S: time-averaged log-mel bands.
- **Probes.** (a) Logistic regression on standardised features, class-weighted, L2 strength chosen on val sites. (b) Attentive probe: one attention pooling layer over frames and a linear layer, 3 seeds, early stopping on val sites.
- **Tasks.** Ecotype (5 classes, and 4 classes without SAR); species class (killer whale, humpback, abiotic; "undetermined biological" reported apart).
- **Metrics.** Macro one-vs-rest AUC (main) and balanced accuracy.

### 5.3 Controls

- **Chance:** the same probes with training labels shuffled.
- **Site leakage:** a probe predicting the site, trained and scored on a clip-level split inside train sites (the only use of a clip-level split). It says how much site identity each representation carries, which bounds how much of an ecotype score may come from the site.
- **Speech:** reconstruction of the speech set by D0, D1 and D2.

### 5.4 Uncertainty

- 95 % intervals by bootstrap over recording files, stratified by label, 2,000 resamples. Site-level bootstrap is not possible with three ecotypes on a single test site; intervals therefore describe variation between recordings, not between sites.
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
| H3 | Distillation puts more ecotype information in the first codebook, at identical bitrate | D2 minus D1 (first codebook, ecotype, linear probe) is at least 0.03, interval excluding 0 |
| H4 | Fine-tuning costs a bounded amount on speech | speech mel distance of D1 and D2 at most 20 % above D0 |

Outcomes: **supported**, **not supported** (interval excludes the threshold on the wrong side) or **inconclusive**. H3 is always reported together with the reconstruction cost of D2 against D1 in the common band, and with the result without SAR; if H3 holds only with SAR, it is reported as not robust.

## 8. Stages and gates

| Stage | Content | Data touched | Cost | Gate to pass |
|---|---|---|---|---|
| 0. Pipeline checks | Metrics give a perfect score on identical signals and degrade with added noise; a codec round trip runs on 80 clips; shuffled-label probes sit at chance; run records are written. No number is reported. | 80-clip sample | free | all checks pass; protocol frozen |
| 1. Floor and ceiling | Probes on S and A (all AVES layers), site-leakage control | train, val | free (CPU or free GPU) | on val sites, A beats S and chance on ecotype with intervals apart. Otherwise the cross-site task is not learnable as posed: stop and revise |
| 2. Off-the-shelf codecs | M and D0: reconstruction, probing per codebook, speech control; S and A scored on test | train, val, test | free GPU | H1 has an outcome. If codecs already match A, the question is void: stop and report |
| 3. Pilot | D1 and D2 trained a few hundred steps on about 10 h: losses decrease, distillation weight chosen, time per step measured | train, val | at most 2 € | projected cost of both full runs is at most 14 €. Otherwise steps or hours are cut equally for D1 and D2 |
| 4. Fine-tuning | Full D1, then full D2, same settings | train (val for monitoring) | at most 14 € | both runs finish with the planned steps |
| 5. Final evaluation | D1 and D2 on test sites, once: reconstruction, probing, speech; H2, H3, H4 | test | free GPU | none: outcomes are reported as they are |
| 6. Extensions | section 9, in order, while budget remains | val, then test | remaining budget | |

**Stage 0 outcome (2026-11-26): passed.** Metrics and probes behave as required on constructed cases (unit tests in `tests/test_metrics.py` and `tests/test_probing.py`: identical signals, increasing noise, band isolation, quiet signals, separable classes, shuffled labels at chance). The round trip of 80 train-site clips through off-the-shelf Mimi and DAC ran without error: 8 codebooks at about 12.5 Hz with codes in 0..2047 for Mimi, 9 codebooks at about 86 Hz with codes in 0..1023 for DAC, finite outputs ([`results/stage0_roundtrip.json`](../results/stage0_roundtrip.json), script in `scripts/kaggle_stage0_roundtrip.py`). No reconstruction or probing number was recorded.

Total paid budget: 20 €, of which 4 € are a reserve for a failed or interrupted run.

## 9. Extensions, in order

1. A second training seed for D1 and D2.
2. Distillation weight: one lower and one higher value.
3. A second teacher layer.
4. Sequence-level uses of the tokens (out of scope unless everything above is done).

## 10. Reproducibility

Every reported number comes from a versioned run record written by the code (code commit, split hash, model and revision, number of clips, seeds, date), never copied by hand. Paid runs also record hardware, duration and cost.

## 11. Limits known in advance

- Single-site test for three ecotypes; file-level, not site-level, intervals.
- One training seed per fine-tuned codec.
- AVES was trained on public animal sound collections; an overlap with this corpus cannot be ruled out, which may favour A and D2.
- 29 % of the training audio comes from 16 or 24 kHz recordings and holds nothing above 12 kHz ([DATA.md](DATA.md)); this works against H2.
- Probing measures what a simple reader can extract from tokens, not what the animals encode.

## Change log

- Draft created, not yet frozen.
- Draft: split unit set to the site (the corpus `Dataset` column), after the inventory showed one deployment per site for the large sites.
- Draft v0.2: staged plan with gates, one-factor comparisons, bitrate bracketing against Mimi, probe features and controls, file-level bootstrap, distillation design, numeric thresholds, budget per stage.
- Draft v0.2: training audio set to the 96 h segment list built from annotated regions, instead of a 100 to 200 h target.
- Version 1.0, 2026-11-26: frozen after stage 0. Added the stage 0 outcome and the share of band-limited training audio to the known limits.
