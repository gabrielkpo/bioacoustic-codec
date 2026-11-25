# bioacoustic-codec

A neural audio codec fine-tuned for underwater bioacoustics, starting with killer whale (orca) vocalizations.

> **Status:** framing done, no code yet. Expect breaking changes.

## Why

Recent speech models no longer work on raw audio but on discrete tokens produced by a neural audio codec. These codecs are trained on human speech only, and speech codecs are known to degrade animal sounds. This project adapts the codec itself to bioacoustics instead of only measuring what it loses.

## Plan

| Step | Content | State |
|---|---|---|
| 1 | Measure what off-the-shelf Mimi and DAC lose on annotated orca calls (reconstruction, per-level probing of ecotype and species) | planned |
| 2 | Fine-tune DAC on unlabelled orca audio, without and with a first codebook distilled from a bioacoustic encoder (AVES), at equal bitrate | planned |
| 3 | Release the fine-tuned codec and a short research note | planned |

The evaluation protocol will be frozen in `docs/PROTOCOL.md` before the first measurement.

## Data

NOAA DCLDE 2027 killer whale corpus (public, CC-BY 4.0; Palmer et al., 2025, *Scientific Data*, doi:10.1038/s41597-025-05281-5). Audio is read in place and never committed: the repository only holds code and clip lists.

## Limitations

This is a representation-learning study, not a decoding of orca communication and not an operational detector.

## Development

Conventional Commits, one pull request per change, `pre-commit install` after cloning.
