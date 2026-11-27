# bioacoustic-codec

[![CI](https://github.com/gabrielkpo/bioacoustic-codec/actions/workflows/ci.yml/badge.svg)](https://github.com/gabrielkpo/bioacoustic-codec/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Adapting a neural audio codec to killer whale (orca) hydrophone audio, with a first codebook distilled from a bioacoustic encoder instead of a speech model.

> **Research in progress.** Stages 0 and 1 of the [protocol](docs/PROTOCOL.md) are done; stage 2 (off-the-shelf codecs) is running. No codec has been fine-tuned and no test-site result exists yet: the numbers below are validation-site references, not results of the method.

## Why

Recent speech models (Moshi, and most speech LLMs) no longer work on raw audio: they work on discrete tokens produced by a neural audio codec such as Mimi or DAC. These codecs are trained on speech (Mimi) or on speech, music and everyday sounds (DAC), and speech codecs are known to degrade animal sounds, especially high-frequency calls. Prior work probes speech encoders on animal sounds, or models whale tokens with the codec kept frozen. This project asks a different question: **can we adapt the codec itself so that its tokens keep what matters in a non-human signal?**

## How it works

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: DAC distilled from AVES, probe and fidelity" width="100%">
</p>

**Training.** A sound goes through DAC: an encoder, a latent space of nine codebook levels, and a decoder that rebuilds the sound. AVES, a frozen bioacoustic encoder, receives the same sound; DAC is trained to rebuild the sound and, at its first codebook level, to match what AVES produces.

**Evaluation.** A linear probe reads the latent space and tries to predict the population or the species: this says whether the tokens are readable. The rebuilt sound is compared with the input: this says whether they are faithful. Both are measured for off-the-shelf Mimi and DAC, for DAC fine-tuned without AVES, and for DAC fine-tuned with AVES.

Technical choices and trade-offs:

- **DAC as the base codec** rather than Mimi, because DAC publishes its full training code and MIT weights; Mimi is kept as a reference since its codec training code is not public.
- **Semantic distillation from a bioacoustic encoder** (AVES), mirroring how Mimi distills its first codebook from WavLM. AVES gives frame-level features, which a clip-level encoder such as Perch 2.0 does not.
- **Unlabelled audio for training, labelled calls for evaluation only.**
- **Partial reads instead of a full download** of the 1.62 TB corpus.
- **Equal bitrate comparisons**, so a gain cannot come from spending more bits.

How the code is organised, from the corpus to the scores:

```mermaid
flowchart LR
    A[NOAA bucket<br/>DCLDE 2027] -->|range reads<br/>data.remote, data.audio| B[Clip lists<br/>data.splits, data.segments]
    B -->|data.extract<br/>48 kHz, 24-bit FLAC| C[Clips<br/>with integrity checks]
    C -->|signal.preprocess<br/>offset, 200 Hz high-pass, level| D[Codecs and AVES<br/>scripts/]
    D -->|eval.pooling<br/>call window| E[Probes<br/>eval.probing]
    D --> F[Reconstruction<br/>eval.metrics]
    E --> G[Run records<br/>results/]
    F --> G
```

## Results so far

Stage 1 asks whether the task is learnable across sites before any codec is measured: a linear probe reads a log-mel spectrogram (floor) and AVES, the bioacoustic encoder used as teacher (ceiling). Validation sites only (selection-biased: probe strengths and the AVES layer are chosen on them), preprocessing of the current protocol (200 Hz high-pass); macro one-vs-rest AUC with 95 % bootstrap intervals over recordings; chance is the range of 20 probes trained on shuffled labels.

| Representation | Ecotype (5 classes) | Species (3 classes) |
|---|---|---|
| Log-mel spectrogram | 0.611 (0.577 to 0.645) | 0.611 (0.585 to 0.639) |
| AVES, layer 12 | **0.739** (0.715 to 0.763) | **0.886** (0.871 to 0.900) |
| Chance, AVES (20 shuffles) | 0.46 to 0.55 | 0.41 to 0.55 |
| Chance, log-mel (20 shuffles) | 0.32 to 0.69 | 0.41 to 0.57 |

- AVES carries ecotype information that transfers to new sites; the spectrogram does not rise above its own chance range for ecotype.
- Inside a single site, where the background is shared, AVES still separates ecotypes (0.68 and 0.90 at the two validation sites holding several ecotypes).
- Both representations identify the recording site easily (balanced accuracy 0.79 to 0.87 against 0.06 by chance): site leakage is the main threat, hence the site-level split and the controls of the protocol.
- Four validation sites, one of which holds 58 % of the ecotype clips: these numbers guide choices, they do not state a level of performance.

Records: [`results/stage1.json`](results/stage1.json), [`results/stage1b.json`](results/stage1b.json). Chance ranges and within-site scores were measured with the 500 Hz filter of protocol version 1.2.

## Status / Roadmap

Stages follow the [protocol](docs/PROTOCOL.md) (section 8); each one has a gate written before it is run.

| Stage | Content | State |
|---|---|---|
| Data | Partial reads of the public bucket, site-level split, evaluation clips and training audio ([docs/DATA.md](docs/DATA.md)); signal study and preprocessing ([docs/SIGNAL.md](docs/SIGNAL.md)) | done |
| 0 | Pipeline checks (metrics, probes, codec round trip); protocol frozen | done |
| 1 | Floor (log-mel) and ceiling (AVES) probes, controls, preprocessing checks | done |
| 2 | Off-the-shelf Mimi and DAC: probing per codebook level, reconstruction, speech control | running |
| 3 | Timed pilot of the fine-tuning (small paid GPU budget) | planned |
| 4 | DAC fine-tuned without and with the AVES-distilled first codebook | planned |
| 5 | Single evaluation on test sites; release of the fine-tuned codec and a short research note | planned |

## Evaluation plan

Written before the first measurement and revised after stage 1 by logged amendments, before any codec was scored; the full protocol is in [docs/PROTOCOL.md](docs/PROTOCOL.md).

- **Preprocessing:** offset removal, 200 Hz zero-phase high-pass and a level step, identical for every site and system, with settings chosen on train sites ([docs/SIGNAL.md](docs/SIGNAL.md)).
- **Staged:** the stages of the roadmap above, each with a gate; test sites are scored once, at the end.
- **Reconstruction:** multi-scale mel distance and SI-SDR on held-out orca calls, in the band shared by all codecs (0.2 to 12 kHz) and in the 12 to 22 kHz band for DAC variants.
- **Information kept per codebook level:** linear and attentive probes for ecotype (5 classes) and species, on the frames of the annotated call, with bootstrap intervals over held-out recordings, plus chance, site-leakage, within-site and call-removed controls.
- **Speech control:** reconstruction quality on a small speech set, before and after fine-tuning.
- **Main comparison:** fine-tuned DAC with and without the distilled first codebook, at identical bitrate, on ecotype probing from the first codebook. Thresholds are written in the protocol; a null or negative result is reported as such.

## Data

NOAA DCLDE 2027 killer whale corpus: about 1,066 h of audio according to its paper, 32 sites and 10 data providers in its annotations, 16 to 256 kHz, with call-level annotations including ecotype. Licence: CC-BY 4.0 (licence file in the public bucket). Cite: Palmer et al., 2025, *Scientific Data*, [doi:10.1038/s41597-025-05281-5](https://doi.org/10.1038/s41597-025-05281-5).

Audio is read in place over HTTP range requests and never committed; the repository holds code, clip lists, split definitions and run records. Details: [docs/DATA.md](docs/DATA.md) and [docs/SIGNAL.md](docs/SIGNAL.md).

## Limitations

- This is a representation-learning study. It does not decode orca communication and is not an operational detector.
- The corpus is mostly from the North-East Pacific; results may not transfer to other regions or species.
- Codecs run at 24 to 44.1 kHz while some calls and clicks go higher; part of the signal is out of band by design.
- Compute is free and small rented GPUs, so the codec is fine-tuned, not trained from scratch, with one training seed per variant.
- Three ecotypes are tested on a single site each, and confidence intervals are taken over recordings, not sites: they understate the uncertainty.
- Split units are the corpus `Dataset` values; five validation and test units share a recording location or a recorder with a train unit. Results are also given without them ([docs/DATA.md](docs/DATA.md)).

## Run it

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run pytest
curl -sSf --create-dirs -o data/Annotations.csv https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/Annotations.csv
uv run python -m bioacoustic_codec.data.extract --clips splits/eval_clips.csv --out data/clips --limit 50
```

The last command reads up to 50 evaluation clips, spread over the labels, from the public bucket (no account needed). Full extraction and the codec runs are done on Kaggle; see [`scripts/README.md`](scripts/README.md).

## Project structure

| Path | Content |
|---|---|
| `src/bioacoustic_codec/data/` | Range reads of the bucket, annotations, site split, clip and segment lists, extraction |
| `src/bioacoustic_codec/signal/` | Signal measures, preprocessing chain, integrity checks |
| `src/bioacoustic_codec/eval/` | Reconstruction metrics, log-mel features, call-window pooling, linear probes with bootstrap intervals |
| `scripts/` | Kaggle and local scripts that produced each run record |
| `splits/` | Site assignment, evaluation clip list, training segment list (versioned) |
| `results/` | Run records (JSON) behind every number in the documentation |
| `docs/` | Protocol, data card, signal study, figures |
| `tests/` | Unit tests, offline (fake bucket, synthetic signals) |

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

CI runs these commands (`mypy` checks `src/` and `tests/`; scripts are linted, not type-checked). Conventional Commits, one pull request per change, `pre-commit install` after cloning.

## License

Code: [MIT](LICENSE). Files derived from the corpus (clip and segment lists in `splits/`, figures in `docs/figures/` made from its audio) are under the corpus licence, CC-BY 4.0.

Data and models used, not redistributed here:

- NOAA DCLDE 2027 killer whale corpus, CC-BY 4.0. Cite Palmer et al., 2025, *Scientific Data*, [doi:10.1038/s41597-025-05281-5](https://doi.org/10.1038/s41597-025-05281-5). Credits to NOAA and the data providers of the corpus.
- [Mimi](https://huggingface.co/kyutai/mimi) (Kyutai), CC-BY 4.0.
- [DAC](https://github.com/descriptinc/descript-audio-codec) (Descript), MIT.
- [AVES](https://github.com/earthspecies/aves) (Earth Species Project), MIT.
