# Scripts

One-off scripts that produced the run records in [`results/`](../results/). They are kept so that every number in the documentation can be traced to the code that computed it; each record holds the commit it was produced from (`code_commit`).

## Local scripts

| Script | What it does | Writes |
|---|---|---|
| `explore_signal.py` | Signal exploration on a train-site sample (spectrograms, SNR, site backgrounds) | `docs/figures/signal_*.png`, `results/signal_exploration.json` |
| `plot_preprocessing_study.py` | Figures of the preprocessing study | `docs/figures/preprocessing_*.png` |
| `summarise_extraction.py` | Run record of an extraction, from its manifests | `results/*_extraction_summary.json` |
| `check_repo_data.py` | Checks run in CI: splits without shared sites, clip lists matching their records, run records well formed | (none) |

They need the clips extracted locally with `python -m bioacoustic_codec.data.extract` and `uv run --with matplotlib`.

## Kaggle scripts

The audio is extracted to, and processed on, Kaggle (free GPU). Each script runs as a Kaggle script with two inputs:

- a private dataset holding the wheel of this package (`uv build --wheel`) and a `COMMIT` file with the commit it was built from;
- the output of a script that ran `python -m bioacoustic_codec.data.extract` on `splits/eval_clips.csv` (folder `eval_clips/` with its `manifest.csv`).

Model weights are downloaded at run time and never committed: AVES is checked against its SHA-256, Mimi is pinned to a model revision, DAC to a package version. Test sites are only read by the stages the protocol allows.

| Script | Protocol stage | Writes |
|---|---|---|
| `kaggle_stage0_roundtrip.py` | 0: round trip of 80 clips through Mimi and DAC | `results/stage0_roundtrip.json` |
| `kaggle_preprocessing_study.py` | choice of the preprocessing settings, train sites | `results/preprocessing_study.json` |
| `kaggle_stage1.py` | 1: log-mel floor, AVES ceiling and controls, train and validation sites | `results/stage1.json` |
| `kaggle_stage1b.py` | 1, complementary run: chance over 20 shuffles, per-site scores, both cut-offs and levels | `results/stage1b.json` |

Most scripts can be tried locally on a small sample through environment variables (`STUDY_CLIPS`, `STAGE1_CLIPS`, `STAGE1B_CLIPS` pointing to a folder with a `manifest.csv`, and a `*_LIMIT` to cap the number of clips).

## What the records hold, and what they do not

- `code_commit` in a Kaggle record is the commit of the package wheel the run installed. The script itself was committed with the record, often on a later commit; read the script at the commit that added the record.
- Records written before stage 2b hold the commit, clip counts and settings, but not the SHA-256 of the split files, the model revisions or library versions; the split files are versioned, so the commit identifies them. `results/stage0_roundtrip.json` also carries a `date` and a `note` added by hand when it was committed.
- Local inputs not produced by a versioned command: `data/objects.json` is the bucket listing (`bioacoustic_codec.data.remote.list_objects()` written as JSON), and `data/signal_sample.csv` is described in [`docs/SIGNAL.md`](../docs/SIGNAL.md) (section Reproduce).
