# Data card

## Source

| Item | Value |
|---|---|
| Corpus | NOAA DCLDE 2027 killer whale (*Orcinus orca*) ecotype and other species annotations |
| Location | public bucket `gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/`, read over HTTPS, no account needed |
| Licence | CC-BY 4.0 (licence file in the bucket) |
| Citation | Palmer et al., 2025, *Scientific Data*, [doi:10.1038/s41597-025-05281-5](https://doi.org/10.1038/s41597-025-05281-5) |
| Size | 13,419 objects, about 1.62 TB; 13,091 audio files (FLAC and WAV), 10 provider folders |

Nothing from the corpus is committed. Only code, clip lists, split definitions and small run records are versioned.

## Annotations (`Annotations.csv`, 50 MB)

Counts are produced by `bioacoustic_codec.data.annotations.summarize` and stored in [`results/data_access_probe.json`](../results/data_access_probe.json).

| Item | Value |
|---|---|
| Annotations | 207,574, on 13,084 audio files |
| Files listed but absent from the bucket | 11 (excluded) |
| Species classes | humpback 124,977 · killer whale 59,107 · undetermined biological 11,821 · abiotic 11,669 |
| Killer whale calls with ecotype | SRKW 20,908 · TKW 12,707 · NRKW 8,266 · SAR 8,078 · OKW 2,698 |
| Sites (`Dataset` column) | 32 |
| Annotation level | detection 169,282 · call 37,624 · file 668 |
| Median annotation length | 0.55 s |
| Sample rates seen | 16 kHz to 256 kHz depending on provider |

## Partial reads (milestone M1)

`python -m bioacoustic_codec.data.probe` reads 5 s around annotated calls in 3 random files per provider, using HTTP range requests (`RangeFile`) instead of downloading files:

- FLAC goes through libsndfile on the ranged file object.
- WAV is parsed directly (`parse_wav_header`): some provider files are over 4 GiB and written as plain RIFF with an overflowing `data` size field, which libsndfile rejects; the parser clamps the size to the file length.

The run record with every read (provider, sample rate, bytes transferred, wall time) is in [`results/data_access_probe.json`](../results/data_access_probe.json). In short, reads succeed for all ten providers, including a 45 GiB file, and a 5 s extract transfers a few MiB at most, so a full download is never needed.

## Constraints found for the split (milestone M2)

The split is by site, never by clip or file. The annotations make this harder for some ecotypes:

| Ecotype | Sites with annotated calls |
|---|---|
| TKW | 22 |
| SRKW | 17 |
| OKW | 6 |
| NRKW | 3 |
| SAR | 2 |

SAR calls come from only two sites, both from one provider, and those sites contain no other ecotype. Ecotype and site are therefore confounded for SAR: a probe could recognise the site rather than the population. M2 must decide how to handle this (for example a leave-one-site-out evaluation for SAR, or reporting ecotype results with and without SAR), and the choice is frozen in `PROTOCOL.md` before any measurement.
