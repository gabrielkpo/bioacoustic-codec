# bioacoustic-codec

A neural audio codec fine-tuned for underwater bioacoustics, starting with killer whale (orca) vocalizations, with a first codebook distilled from a bioacoustic encoder instead of a speech model.

> **Status:** step 0 of 3 done (protocol frozen, data access working, evaluation clips and training audio extracted). Expect breaking changes. See [Roadmap](#status--roadmap).

## Why

Recent speech models (Moshi, and most speech LLMs) no longer work on raw audio: they work on discrete tokens produced by a neural audio codec such as Mimi or DAC. These codecs are trained on human speech only, and speech codecs are known to degrade animal sounds, especially high-frequency calls. Prior work probes speech encoders on animal sounds, or models whale tokens with the codec kept frozen. This project asks a different question: **can we adapt the codec itself so that its tokens keep what matters in a non-human signal?**

## How it works

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: DAC distilled from AVES, probe and fidelity" width="100%">
</p>

**Training.** A sound goes through DAC: an encoder, a latent space of nine codebook levels, and a decoder that rebuilds the sound. AVES, a frozen bioacoustic encoder, receives the same sound; DAC is trained to rebuild the sound and, at its first codebook level, to match what AVES produces.

**Evaluation.** A linear probe reads the latent space and tries to predict the population or the species: this says whether the tokens are readable. The rebuilt sound is compared with the input: this says whether they are faithful. Both are measured for off-the-shelf Mimi and DAC, for DAC fine-tuned without AVES, and for DAC fine-tuned with AVES.

Data come from the NOAA DCLDE 2027 killer whale corpus, read in place by partial requests; unlabelled audio is used for training and annotated calls for evaluation only.

Technical choices and trade-offs:

- **DAC as the base codec** rather than Mimi, because DAC publishes its full training code and MIT weights; Mimi is kept as a reference since its codec training code is not public.
- **Semantic distillation from a bioacoustic encoder** (AVES), mirroring how Mimi distills its first codebook from WavLM. AVES gives frame-level features, which a clip-level encoder such as Perch 2.0 does not.
- **Unlabelled audio for training, labelled calls for evaluation only.** The codec needs no labels, so most of the corpus is usable; the annotated calls are kept for measurement.
- **Partial reads instead of a full download.** The corpus is 1.62 TB; only the needed segments are read and resampled.
- **Equal bitrate comparisons**, so a gain cannot come from spending more bits.

## Status / Roadmap

| Step | Content | State |
|---|---|---|
| 0 | Repository foundation, evaluation protocol ([docs/PROTOCOL.md](docs/PROTOCOL.md)) | done (protocol frozen, v1.3) |
| 0.5 | Data access: partial reads from the public bucket, annotation inventory ([docs/DATA.md](docs/DATA.md)) | done |
| 0.6 | Site-level split, evaluation clips and training segments ([splits/](splits/)), audio extracted | done |
| 1 | Baseline: what off-the-shelf Mimi and DAC lose on annotated orca calls (reconstruction, per-level probing) | planned |
| 2 | Fine-tuned DAC, without and with an AVES-distilled first codebook, at equal bitrate; speech degradation control | planned |
| 3 | Release of the fine-tuned codec and a short research note | planned |

## Evaluation plan

Written before any measurement; the full protocol is in [docs/PROTOCOL.md](docs/PROTOCOL.md).

- **Preprocessing:** offset removal, 200 Hz zero-phase high-pass and a level step, identical for every site and system, with settings chosen on train sites ([docs/SIGNAL.md](docs/SIGNAL.md)).
- **Staged:** pipeline checks, then floor and ceiling references, then off-the-shelf codecs, then a timed pilot, then the two fine-tuning runs, then one final evaluation on test sites. Each stage has a gate.
- **Reconstruction:** multi-scale mel distance and SI-SDR on held-out orca calls, in the band shared by all codecs (0.2 to 12 kHz) and in the 12 to 22 kHz band for DAC variants.
- **Information kept per codebook level:** linear and attentive probes for ecotype (5 classes) and species, on the frames of the annotated call, with bootstrap intervals over held-out recordings, plus chance, site-leakage, within-site and call-removed controls.
- **Speech control:** reconstruction quality on a small speech set, before and after fine-tuning.
- **Main comparison:** fine-tuned DAC with and without the distilled first codebook, at identical bitrate, on ecotype probing from the first codebook. Thresholds are written in the protocol; a null or negative result is reported as such.

## Data

NOAA DCLDE 2027 killer whale corpus: about 1,066 h of audio, 32 deployments, 10 data providers, 16 to 256 kHz, with call-level annotations including ecotype. Licence: CC-BY 4.0 (licence file in the public bucket). Cite: Palmer et al., 2025, *Scientific Data*, [doi:10.1038/s41597-025-05281-5](https://doi.org/10.1038/s41597-025-05281-5).

Audio is read in place over HTTP range requests and never committed. The repository holds code, clip lists, split definitions and small run records only. Details and counts: [docs/DATA.md](docs/DATA.md). A first look at the signal itself (spectrograms, noise, differences between sites): [docs/SIGNAL.md](docs/SIGNAL.md).

## Limitations

- This is a representation-learning study. It does not decode orca communication and is not an operational detector.
- The corpus is mostly from the North-East Pacific; results may not transfer to other regions or species.
- Codecs run at 24 to 44.1 kHz while some calls and clicks go higher; part of the signal is out of band by design.
- Compute is a single rented GPU, so the codec is fine-tuned, not trained from scratch.

## Development

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

CI runs exactly these commands. To probe data access (needs network, writes a run record):

```bash
curl -sSfo data/Annotations.csv https://storage.googleapis.com/noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/Annotations.csv
uv run python -m bioacoustic_codec.data.probe --annotations data/Annotations.csv --out results/data_access_probe.json
```

Conventional Commits, one pull request per change, `pre-commit install` after cloning.

## License

Code: [MIT](LICENSE).

Data and models used, not redistributed here:

- NOAA DCLDE 2027 killer whale corpus, CC-BY 4.0. Cite Palmer et al., 2025, *Scientific Data*, [doi:10.1038/s41597-025-05281-5](https://doi.org/10.1038/s41597-025-05281-5). Credits to NOAA and the data providers of the corpus.
- [Mimi](https://huggingface.co/kyutai/mimi) (Kyutai), CC-BY 4.0.
- [DAC](https://github.com/descriptinc/descript-audio-codec) (Descript), MIT.
- [AVES](https://github.com/earthspecies/aves) (Earth Species Project), MIT.
