# Data card

## Source

| Item | Value |
|---|---|
| Corpus | NOAA DCLDE 2027 killer whale (*Orcinus orca*) ecotype and other species annotations |
| Location | public bucket `gs://noaa-passive-bioacoustic/dclde/2027/dclde_2027_killer_whales/`, read over HTTPS, no account needed |
| Licence | CC-BY 4.0 (licence file in the bucket) |
| Citation | Palmer et al., 2025, *Scientific Data*, [doi:10.1038/s41597-025-05281-5](https://doi.org/10.1038/s41597-025-05281-5) |
| Size | 13,419 objects, about 1.62 TB; 13,091 audio files (FLAC and WAV) in 9 provider folders; 10 providers in the annotations |

No audio from the corpus is committed. The repository holds code, run records, and data derived from the corpus annotations and audio: clip and segment lists, the site assignment, and figures. Those derived files are under the corpus licence, CC-BY 4.0, not under the MIT licence of the code; cite Palmer et al., 2025 when reusing them.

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

## Partial reads

`python -m bioacoustic_codec.data.probe` reads 5 s around annotated calls in 3 random files per provider, using HTTP range requests (`RangeFile`) instead of downloading files:

- FLAC goes through libsndfile on the ranged file object.
- WAV is parsed directly (`parse_wav_header`): some provider files are over 4 GiB and written as plain RIFF with an overflowing `data` size field, which libsndfile rejects; the parser clamps the size to the file length.

The run record with every read (provider, sample rate, bytes transferred, wall time) is in [`results/data_access_probe.json`](../results/data_access_probe.json). In short, reads succeed for all ten providers, including a 45 GiB file, and a 5 s extract transfers a few MiB at most, so a full download is never needed.

## Constraints found for the split

The split is by site, never by clip or file. The annotations make this harder for some ecotypes:

| Ecotype | Sites with annotated calls |
|---|---|
| TKW | 22 |
| SRKW | 17 |
| OKW | 6 |
| NRKW | 3 |
| SAR | 2 |

SAR calls come from only two sites, both from one provider, and those sites contain no other ecotype. Ecotype and site are therefore confounded for SAR: a probe could recognise the site rather than the population. The protocol reports ecotype results with and without SAR.

## Split and evaluation clips

`python -m bioacoustic_codec.data.build_splits` assigns each site to train, val or test by a seeded random search (seed 0), then lists evaluation clips. Outputs, all versioned: [`splits/sites.json`](../splits/sites.json), [`splits/eval_clips.csv`](../splits/eval_clips.csv), [`results/splits_summary.json`](../results/splits_summary.json).

Rules:

- **Unit:** the site. Every annotation of a site goes to one split.
- **Hard constraint:** an ecotype seen at 2 sites appears in train and test; an ecotype seen at 3 sites or more appears in train, val and test.
- **Target:** about 15 % (val) and 20 % (test) of ecotype-labelled killer whale calls, and each ecotype's val and test shares close to those targets.
- **Clips:** 5 s centred on an annotation, at most 400 per (label, site), no two clip centres of the same file closer than 5 s. Killer whale calls without ecotype are excluded.

Result: 21 train, 4 val and 7 test sites; 17,736 clips.

| Label | Train | Val | Test |
|---|---|---|---|
| KW SRKW | 3,337 | 755 | 800 |
| KW TKW | 2,191 | 516 | 495 |
| KW OKW | 756 | 400 | 149 |
| KW NRKW | 400 | 400 | 158 |
| KW SAR | 400 | 0 | 400 |
| Humpback | 975 | 625 | 501 |
| Abiotic | 2,101 | 764 | 326 |
| Undetermined biological | 820 | 450 | 17 |

Known weaknesses, to report with every result:

- NRKW, OKW and SAR are each tested on a **single site**; their test scores carry a site effect that cannot be separated.
- SAR has no validation site (only two sites exist) and its two sites come from one provider and contain no other ecotype. Ecotype results are reported with and without SAR.
- "Undetermined biological" has only 17 test clips; species results report it separately and are not averaged with it.
- **The unit is the `Dataset` column, not always a distinct place or instrument.** Some validation and test units were recorded at the same location as a train unit, or with the same recorder, at another time. No recording file is in two splits, but the background and the instrument of these units are not new to a probe:

| Validation or test unit | Shares with a train unit |
|---|---|
| StrGeoN2 (test) | the recording location of StrGeoN1 (same provider folder) |
| StrGeoS1 (validation) | the recording location of StrGeoS2 |
| KB_67383303 (test) | the location KB of KB_5354 |
| KB_67424266 (test) | the location KB of KB_5354, and the recorder 67424266 of HE_67424266 and RB_67424266 |
| RB_335826997 (test) | the location RB of RB_67424266 |

  These units hold 500 of the 2,846 test clips (StrGeoN2 144, KB_67383303 149, KB_67424266 199, RB_335826997 8) and the 344 validation clips of StrGeoS1. Grouping them would have merged the two SAR units into one group, leaving SAR untestable; the split was kept and the main results are also reported without these units (protocol, section 5.3).
- 34 pairs of evaluation clips overlap within a file: clips of annotations closer than 2.5 s to the start of a file are shifted to start at 0 s after their centres were spaced, so they can overlap the next clip. They stay within one split.

## Clip extraction

`python -m bioacoustic_codec.data.extract` reads each listed clip with ranged requests, resamples it with a polyphase filter (`scipy.signal.resample_poly`, anti-aliased) to a common rate (48 kHz by default), and writes 24-bit FLAC files plus a `manifest.csv` (clip id, status, source sample rate, bytes transferred). It is resumable: existing clips are skipped. A clip that starts past the end of its file is recorded as `empty` and no file is written. The manifest also holds integrity measures taken on the source samples before resampling (duration read, offset, saturation, longest held value, spread in quantisation steps), see [SIGNAL.md](SIGNAL.md).

On an 80-clip sample (10 per label), every clip was written; 16 parallel reads took 25 s, transferred about 2 MiB per clip and wrote about 96 KB per clip. Projected for the 17,736 evaluation clips: about 1.5 h, 36 GB transferred, 1.7 GB written.

Clips recorded below 48 kHz (16 kHz and 24 kHz providers) are upsampled and hold no content above their original Nyquist frequency. The manifest keeps the source rate so that band-limited metrics (for example above 10 kHz) only use clips whose source rate covers the band.

Files are written in 24 bits because some sources are 24-bit recordings so quiet that a 16-bit copy keeps only a few quantisation steps (found during the signal exploration, see [SIGNAL.md](SIGNAL.md)). The lists were first extracted in 16 bits, then again in 24 bits; the records below describe the 24-bit extraction used from stage 1 on. They are computed from the extraction manifests by `scripts/summarise_extraction.py`, which also writes the SHA-256 of the clip list and of each manifest.

Full run on the evaluation list: all 17,736 clips written, 32.4 GB transferred. 5,025 clips come from recordings at 20 kHz or below and 1,436 from 24 kHz recordings. Integrity measures taken on the source samples flag 2 clips without signal (excluded), 194 short clips (cut by the end of their file), 12 saturated clips (all at one train site) and 1,130 coarse clips (a few quantisation steps of spread, concentrated at a few sites); the saturation counts come from the extraction-time code, which counted only the larger of the two rails. Record: [`results/eval_extraction_summary.json`](../results/eval_extraction_summary.json).

## Training segments

`python -m bioacoustic_codec.data.segments` lists the audio used to fine-tune the codec, from train sites only. Outputs: [`splits/train_segments.csv.gz`](../splits/train_segments.csv.gz) and [`results/train_segments_summary.json`](../results/train_segments_summary.json).

File lengths are not known without reading every header, so segments sit on a fixed 10 s grid and only where an annotation says there is sound:

- every cell holding a killer whale annotation (18,983 cells);
- the cells next to those, inside the annotated span of the file, as acoustic context (10,754);
- cells holding only other annotations (humpback, abiotic, undetermined), at most 1,800 per site, drawn with seed 0 (4,884). Without this cap one site would bring 136 h of humpback song.

Result: 34,621 segments, 96.2 h, from 4,442 files. Three sites carry 59 % of it (`WVanIsl` 24.2 h, `HaroStraitSouth` 16.3 h, `HaroStraitNorth` 16.0 h).

Labels only place the segments; the codec never sees them. The list overlaps the train-site evaluation clips, which is intended: both belong to the training side, and test and val sites are absent from it. The segment extraction uses the same command as the clips, with `--clips splits/train_segments.csv.gz`.

Full run on the training list: all 34,621 segments written, 101 GB transferred. 8,719 segments (25 %) come from 16.384 kHz recordings and 1,307 (4 %) from 24 kHz recordings, so 29 % of the training audio holds nothing above 12 kHz. Integrity flags: 20 short, 16 saturated, 1 dropout, 674 coarse. Record: [`results/train_extraction_summary.json`](../results/train_extraction_summary.json).
