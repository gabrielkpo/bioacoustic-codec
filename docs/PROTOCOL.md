# Evaluation protocol

**State: draft.** This file is frozen (version and date below) before the first measurement. Any later change is logged in the change log at the bottom, with its reason.

## 1. Question

Can a neural audio codec, fine-tuned on unlabelled orca audio with a first codebook distilled from a bioacoustic encoder, keep more ecotype and species information in its tokens than off-the-shelf speech codecs, at equal bitrate?

## 2. Data

- **Corpus:** NOAA DCLDE 2027 killer whale corpus, public bucket, CC-BY 4.0.
- **Evaluation clips:** fixed-length clips centred on annotated calls, balanced by ecotype and deployment as far as the annotations allow. Target size about 20,000 clips.
- **Training audio:** unlabelled audio from training deployments only, target 100 to 200 h after resampling.
- **Split:** by site, never by clip or file, to avoid leakage between recordings of the same session. The site assignment is in `splits/sites.json` and its construction in `docs/DATA.md`. Test sites are never used for training, distillation or hyper-parameter choices. NRKW, OKW and SAR are each tested on a single site, SAR has no validation site, and SAR sites contain no other ecotype: ecotype results are reported with and without SAR.
- **Speech control:** a small public speech set (to be fixed at freeze time), used only to measure degradation.

## 3. Systems compared

| System | Role |
|---|---|
| Mimi (off-the-shelf) | speech codec reference, first codebook distilled from WavLM |
| DAC (off-the-shelf) | base codec, speech and general audio |
| DAC fine-tuned, no teacher | effect of in-domain data alone |
| DAC fine-tuned, AVES-distilled first codebook | main contribution |
| AVES (encoder, not a codec) | upper reference for probing |

All codecs are compared at the same bitrate (same frame rate and number of codebooks) unless stated otherwise.

## 4. Metrics

- **Reconstruction:** multi-scale mel distance and SI-SDR on test clips, overall and restricted to the band above 10 kHz.
- **Probing:** for each codebook level and for the continuous latents, a linear probe and a small attentive probe, trained on train deployments and scored on test deployments. Tasks: ecotype (5 classes), species (orca, humpback, abiotic, undetermined). Metric: macro AUC and balanced accuracy.
- **Uncertainty:** 95 % bootstrap intervals over test deployments; several seeds for any trained component.
- **Speech control:** the same reconstruction metrics on the speech set, before and after fine-tuning.

## 5. Hypotheses (to freeze)

- **H1.** Off-the-shelf codecs lose most ecotype information in their first codebook compared with AVES.
- **H2.** Fine-tuning DAC on orca audio improves reconstruction above 10 kHz.
- **H3.** The AVES-distilled first codebook beats the non-distilled fine-tuned DAC on ecotype probing from that codebook, at equal bitrate.
- **H4.** Speech reconstruction degrades by a bounded amount after fine-tuning (threshold to fix at freeze time).

Each hypothesis is reported as supported, not supported or inconclusive, with its numbers.

## 6. Reproducibility

Every reported number comes from a versioned run record (code commit, data split hash, model and revision, number of clips, seed, date) written by the code, not copied by hand.

## Change log

- Draft created, not yet frozen.
- Draft: split unit set to the site (the corpus `Dataset` column), after the inventory showed one deployment per site for the large sites.
