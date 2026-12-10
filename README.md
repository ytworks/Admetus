# Admetus

[![CI](https://github.com/ytworks/Admetus/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/Admetus/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)
[![Models](https://img.shields.io/badge/models-v0.1.0-blue.svg)](https://github.com/ytworks/Admetus/releases/tag/models-v0.1.0)

**English** | [日本語](README.ja.md)

Admetus predicts ADMET properties from SMILES. It trains one LightGBM fold ensemble per public
dataset, over a Morgan fingerprint concatenated with a 2D pharmacophore signature, and serves them
through a command line built for programs rather than people: self-describing, non-interactive,
with stable exit codes.

Give it a CSV with a SMILES column and it appends prediction columns, leaving every other column
byte for byte as it found them.

```bash
admetus models pull --all
admetus predict -i compounds.csv -o predicted.csv --all
```

> **Status: version 0.1, and the interfaces may still change.** Trained bundles for all 29
> endpoints are published as the
> [`models-v0.1.0`](https://github.com/ytworks/Admetus/releases/tag/models-v0.1.0) release;
> `admetus models pull --all` installs them, verifying every archive. These are statistical models
> fitted to public ADMET measurements, for research use: they do not replace an assay, and nothing
> here is validated for clinical or regulatory decisions.

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [CLI reference](#cli-reference)
- [Output columns](#output-columns)
- [Endpoints](#endpoints)
- [Benchmark](#benchmark)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Development](#development)
- [Contributing](#contributing)
- [Citation](#citation)
- [References](#references)
- [License](#license)

## Features

- **29 endpoints**, one model per public dataset. The 22 datasets of the Therapeutics Data Commons
  ADMET benchmark group, plus 7 further public ADMET datasets.
- **Trained models, published and verified.** `admetus models pull --all` installs 29 bundles,
  checking every archive against a manifest of digests, and refuses a bundle whose column space or
  golden fingerprint disagrees with the install rather than predicting from it.
- **Your other columns are not touched.** Quoting, line endings, byte-order marks, text encoding,
  duplicate column names and column order all survive. Only the SMILES column is interpreted.
- **A molecule that fails is reported, never substituted.** Unparseable input yields empty
  prediction cells and a reason, and does not fail the run.
- **Automatic hyperparameter tuning**, over the same folds the model is
  cross-validated on. Studies are kept in SQLite and resume.
- **Honest numbers.** Every reported metric carries a bootstrap confidence interval, the
  cross-validation score is recorded as biased and never reported as performance, and small
  datasets are flagged so a caller knows not to over-read them.
- **Built for programs.** `admetus endpoints --json` describes every endpoint and output column, so
  a caller can plan an invocation without reading this file. `admetus doctor` says in one call
  whether the install can predict and what to fix if not.
- **A small install to predict with.** Prediction needs RDKit, LightGBM, NumPy, SciPy, click and
  PyYAML. pandas, Optuna and scikit-learn live in the `train` extra, and the prediction path
  imports none of them.

## Requirements

- Python 3.12 or 3.13
- An OpenMP runtime. LightGBM's wheels link against one but do not ship it, so without it the
  first prediction fails with a `dlopen` error that explains nothing. `admetus doctor` names the
  fix.
- macOS (arm64 or x86_64) or Linux (amd64 or arm64)
- Memory is set by how many bundles are loaded, not by how many rows are predicted: a run over all
  29 endpoints peaked at 778 MiB resident for 9,982 molecules and at 686 MiB for 3, and a run over
  one endpoint at 234 MiB. Measured, with the host and the command, in
  [docs/benchmark.md](docs/benchmark.md).
- Disk: the 29 published bundles are 42 MB to download and about 200 MB installed.

## Installation

On macOS, install the OpenMP runtime first.

```bash
brew install libomp
```

On Debian or Ubuntu.

```bash
sudo apt-get install -y libgomp1
```

Then install the package. There is no PyPI release yet, so install from a checkout.

```bash
git clone https://github.com/ytworks/Admetus.git
cd Admetus
uv pip install -e .
```

That is enough to predict. Training, tuning and the official protocol need the `train` extra,
which is where pandas, Optuna and scikit-learn come in.

```bash
uv pip install -e '.[train]'
```

Check that the install can actually predict.

```bash
admetus doctor
```

`doctor` exits 0 when it can, 3 when the install is sound but no bundle is present -- the normal
state of a fresh checkout -- and 1 when the install itself is broken. An automated caller should
accept 0 and 3 and fail on anything else.

### Docker

The image carries the OpenMP runtime, so nothing else is needed. It is published to
`ghcr.io/ytworks/admetus` by the `Publish image` workflow when a `v*` tag is pushed; the only tags
so far are model releases, so until a version is cut, build it from the Dockerfile in this
repository.

```bash
docker build -f docker/Dockerfile -t admetus .
```

```bash
docker run --rm -v "$PWD:/data" admetus endpoints
```

Prediction needs the bundles too. The image reads them from `/models`, so mount the
directory that holds them; mounting only `/data` leaves `/models` an empty volume and
the run cannot find a model.

```bash
docker run --rm -v "$PWD:/data" -v "$PWD/models:/models" admetus predict -i /data/in.csv -o /data/out.csv --endpoint dili
```

## Quickstart

Install the published models. Every archive is checked against the release manifest's digest
before it is unpacked, and the installed bundle then goes through the loader's own verification.

```bash
admetus models pull --all
```

List what can be predicted, and which models are present.

```bash
admetus endpoints
```

Predict for a single structure, without a file.

```bash
admetus predict --smiles 'CC(=O)Oc1ccccc1C(=O)O' --endpoint dili --json
```

Predict for a CSV, appending columns and writing a report. `--all` predicts every endpoint that
has a model; `--strict` turns a failed molecule into a non-zero exit.

```bash
admetus predict -i compounds.csv -o predicted.csv --endpoint dili --report report.json
```

Training is only needed to reproduce a bundle or to change how one is built. Fetch a dataset
first: each dataset's digest is pinned in the registry, so a file that does not match is refused
rather than adopted.

```bash
admetus data fetch --endpoint dili
```

```bash
admetus train --endpoint dili --time-budget 600
```

Train every endpoint. This takes hours, skips endpoints that already have a model, and resumes.

```bash
admetus train --all --time-budget 900
```

Resuming reuses a study's trials only while they can be shown to belong to the same folds. A
study is named after the settings its trials depend on, and one of those -- the fold signature --
was corrected to identify folds by dataset row rather than by position. A run interrupted before
that change therefore tunes from zero once, and says so in a warning naming how many trials it
left behind; they are not adopted, because the old name cannot establish which partition it
measured.

Run the official protocol, which trains on the benchmark group's own published split and scores
its test set once per seed. The number this reports is the one comparable with the leaderboard;
`admetus evaluate` reports this project's own random holdout instead.

```bash
admetus benchmark fetch
```

```bash
admetus benchmark run --all --time-budget 300 --report official.json
```

Package local bundles for a release, with a manifest of digests. Packaging the same bundle twice
gives byte-identical archives.

```bash
admetus models package --out dist/models
```

## How it works

Each endpoint is trained on its own, because the datasets do not share compounds, units or
assays.

1. **Parse the published rows as they are.** The SMILES is handed to RDKit and nothing else is
   done to it: no salt stripping, no charge neutralization, no deduplication. Two rows that
   describe the same molecule therefore stay two rows, and can land on opposite sides of the
   split -- see the limitations below for how often that happens.
2. **Featurize.** A Morgan fingerprint and a 2D pharmacophore signature, concatenated. The
   pharmacophore block enumerates sets of 2 or 3 pharmacophore features and the topological
   distance between each pair, so a bit means something like "a donor and an acceptor 4 to 5 bonds
   apart, with an aromatic 6 to 7 bonds from both".
3. **Hold out 20% at random**, seeded, and split the rest into folds. One model per fold,
   each stopping early on its own validation rows; the ensemble is their mean and the spread
   across them is reported beside the prediction.
4. **Tune and fit each fold on its own.** The automatic tuner is run once per fold, with that
   fold's validation rows as the watchlist, and the booster it settles on is the ensemble member.
   So the folds end up with different parameters, and the trial count is per fold.
5. **Measure once.** The held-out 20% is scored exactly once, with the endpoint's own metric and
   a bootstrap interval.

Nothing else happens to the data on the way. There is no standardization, no duplicate
collapsing, no label transform, no output clamp, no column pruning and no probability
calibration: the label is the published one, and LightGBM gets the whole 89,852-column vector.
Each of those was tried here and removed -- several of them measurably harmful, one of them
badly so. [docs/benchmark.md](docs/benchmark.md) records what each cost.

## CLI reference

Logs go to standard error and data to standard output, so output can be piped. `--json` prints one
machine-readable object and nothing else. Nothing prompts.

| Command | What it does |
|---|---|
| `admetus doctor` | Say whether this install can predict, and what to fix if not |
| `admetus endpoints` | List every endpoint with its task, metric, units and output columns |
| `admetus data fetch` | Download the public datasets and check them against pinned digests |
| `admetus data info` | Describe the fetched datasets after normalization |
| `admetus train` | Tune and train one or more endpoints |
| `admetus evaluate` | Report the held-out metrics recorded at training time |
| `admetus benchmark fetch` | Download the benchmark group's published train/test splits |
| `admetus benchmark run` | Run the official five-seed protocol on those splits |
| `admetus predict` | Add prediction columns to a CSV |
| `admetus models list` | List the model bundles present, optionally verifying them |
| `admetus models show` | Print a bundle's full record |
| `admetus models package` | Package bundles for release, with a manifest of digests |
| `admetus models pull` | Install published bundles, verifying every archive |

Every command that selects endpoints takes a repeatable `--endpoint KEY` plus `--all`.

The command line is the supported interface. The package is importable and `admetus.__version__`
is stable, but the Python API is not: it changes with the pipeline.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. Rows whose prediction is empty do not change this |
| 1 | Unexpected internal error |
| 2 | Usage or input error |
| 3 | Model bundles missing or failing verification |
| 4 | Only under `--strict`, or when every row failed |
| 5 | Network or download failure, so a caller knows retrying may help |
| 130 | Interrupted |

### Environment variables

Every path and resource flag has one, because a sandboxed caller sets environment rather than
rewriting a command line: `ADMETUS_MODELS_DIR`, `ADMETUS_DATA_DIR`, `ADMETUS_CACHE_DIR`,
`ADMETUS_JOBS`.

## Output columns

Two columns per endpoint, appended at the end of the row, and one `admetus_error` column for the
file. `admetus predict --all` therefore adds 58 prediction columns and one error column.

| Column | Meaning |
|---|---|
| `<key>` | The prediction: the mean across the fold models. LightGBM's own probability for classification, **not** calibrated, or a value on the published scale for regression |
| `<key>_ens_sd` | Disagreement across the fold ensemble. On a log-scale endpoint this is named `<key>_sd_log10`, because a standard deviation of log values is not a standard deviation in the published unit |
| `admetus_error` | Why a molecule could not be used. Empty when it could |

`--column-prefix` namespaces everything, which makes a collision with your own columns
impossible.

An applicability-domain flag and a conformal prediction interval used to be here. Both were
removed: measured, the flag carried no information at 16 of the 29 endpoints -- `dili` reported
water as in-domain -- and the interval over-covered at 8 of 9 regression endpoints by enough to
be unusable. Neither was asked for, and a column that looks like a safeguard without being one
is worse than no column.

`<key>_ens_sd` is deliberately not called a confidence. It measures how much the fold models
disagree, which is only one component of uncertainty and, for classification, is largely a function
of the prediction itself.

## Endpoints

29 endpoints. The 22 unmarked ones are the datasets of the Therapeutics Data Commons ADMET
benchmark group, and they are the ones the official protocol below can be run on; the 7 marked
† are further public datasets with no published split.

| Area | Endpoints |
|---|---|
| Absorption | `caco2`, `pampa`†, `hia`, `pgp`, `bioavailability` |
| Distribution | `lipophilicity`, `solubility`, `bbb`, `ppbr`, `vdss` |
| Metabolism | `cyp1a2_veith`†, `cyp2c9_veith`, `cyp2c19_veith`†, `cyp2d6_veith`, `cyp3a4_veith`, `cyp2c9_substrate`, `cyp2d6_substrate`, `cyp3a4_substrate` |
| Excretion | `half_life`, `clearance_hepatocyte`, `clearance_microsome` |
| Toxicity | `ld50`, `herg`, `herg_karim`†, `ames`, `dili`, `carcinogens`†, `skin_reaction`†, `tox21_nr_ar`† |

`admetus endpoints --json` gives the full description of each, including units, metric, the output
columns it adds, and whether a model is available locally.

Three things worth knowing before reading several columns together:

- `herg` and `herg_karim` are different curations of the same assay with substantial compound
  overlap. Their two columns are not independent evidence. For prediction prefer `herg_karim`,
  which is 20 times larger; for comparison with the published leaderboard use `herg`.
- The five CYP inhibition panels come from the same screening library, so their errors are
  correlated.
- `tox21_nr_ar` is one assay, the androgen receptor, not general toxicity.

## Benchmark

Every number below was measured by a run this repository can reproduce. None is an estimate,
and no gap is filled.

### Held-out, on the random 20%

The split is the reference implementation's: `train_test_split(test_size=0.2, random_state=0)`,
then 3 folds over the training portion. The held-out fifth is scored once, after training, with
2,000 bootstrap resamples for the interval. Nothing selects against it -- not a hyperparameter,
not a feature space -- and the cross-validation scores that did the selecting are recorded in
each bundle, labelled biased, and quoted nowhere.

| Endpoint | Task | Metric | Held-out | 95% CI | n |
|---|---|---|---|---|---|
| `caco2` | regression | mae | 0.3042 | [0.2673, 0.3426] | 182 |
| `pampa` | classification | auroc | 0.7550 | [0.6867, 0.8244] | 407 |
| `hia` | classification | auroc | 0.9948 | [0.9809, 1.0000] | 116 |
| `pgp` | classification | auroc | 0.9468 | [0.9172, 0.9724] | 244 |
| `bioavailability` | classification | auroc | 0.7549 | [0.6330, 0.8680] | 128 |
| `lipophilicity` | regression | mae | 0.5167 | [0.4853, 0.5478] | 840 |
| `solubility` | regression | mae | 0.7797 | [0.7442, 0.8171] | 1996 |
| `bbb` | classification | auroc | 0.9244 | [0.8900, 0.9551] | 408 |
| `ppbr` | regression | mae | 8.2552 | [7.2838, 9.3094] | 323 |
| `vdss` | regression | spearman | 0.3051 | [0.1762, 0.4290] | 226 |
| `cyp2c9_veith` | classification | auprc | 0.8362 | [0.8108, 0.8606] | 2419 |
| `cyp2d6_veith` | classification | auprc | 0.7587 | [0.7210, 0.7953] | 2626 |
| `cyp3a4_veith` | classification | auprc | 0.8791 | [0.8614, 0.8963] | 2466 |
| `cyp1a2_veith` | classification | auprc | 0.9318 | [0.9207, 0.9426] | 2516 |
| `cyp2c19_veith` | classification | auprc | 0.8758 | [0.8570, 0.8940] | 2533 |
| `cyp2c9_substrate` | classification | auprc | 0.3871 | [0.2440, 0.5763] | 134 |
| `cyp2d6_substrate` | classification | auprc | 0.5282 | [0.3830, 0.6996] | 134 |
| `cyp3a4_substrate` | classification | auroc | 0.6455 | [0.5495, 0.7342] | 134 |
| `half_life` | regression | spearman | 0.4355 | [0.2826, 0.5668] | 134 |
| `clearance_hepatocyte` | regression | spearman | 0.4269 | [0.3136, 0.5283] | 243 |
| `clearance_microsome` | regression | spearman | 0.6278 | [0.5430, 0.6984] | 221 |
| `ld50` | regression | mae | 0.4391 | [0.4197, 0.4590] | 1477 |
| `herg` | classification | auroc | 0.8667 | [0.7965, 0.9270] | 131 |
| `herg_karim` | classification | auroc | 0.9240 | [0.9137, 0.9334] | 2689 |
| `ames` | classification | auroc | 0.9027 | [0.8872, 0.9177] | 1456 |
| `dili` | classification | auroc | 0.8793 | [0.7920, 0.9465] | 95 |
| `carcinogens` | classification | auprc | 0.8164 | [0.5499, 0.9753] | 56 |
| `skin_reaction` | classification | auroc | 0.7778 | [0.6567, 0.8874] | 81 |
| `tox21_nr_ar` | classification | auprc | 0.5257 | [0.4111, 0.6287] | 1452 |

These are the bundles the `models-v0.1.0` release ships, trained with
`admetus train --all --time-budget 240`, which is 240 seconds of tuning per fold, so 12 minutes
per endpoint. Reproduce one row with `admetus train --endpoint dili --time-budget 240` and read it
back with `admetus evaluate`.

### Official protocol

The 22 endpoints of the TDC ADMET benchmark group, trained on each dataset's own published
`train_val` split and scored on its published `test` split, five seeds, aggregated the way the
leaderboard aggregates: each seed's score rounded to three decimals, then the mean, with the
**population** standard deviation, rounded.

| Endpoint | Metric | Official protocol | Seeds | Test rows scored | Comparable |
|---|---|---|---|---|---|
| `caco2` | mae | 0.3220 +/- 0.0040 | 5 | 182 | yes |
| `hia` | auroc | 0.9700 +/- 0.0070 | 5 | 117 | yes |
| `pgp` | auroc | 0.9220 +/- 0.0030 | 5 | 245 | yes |
| `bioavailability` | auroc | 0.7110 +/- 0.0170 | 5 | 128 | yes |
| `lipophilicity` | mae | 0.5920 +/- 0.0070 | 5 | 840 | yes |
| `solubility` | mae | 0.9410 +/- 0.0050 | 5 | 1995 of 1997 | no: 1995 of 1997 published test row(s) were scored; the rest could not be featurized |
| `bbb` | auroc | 0.8860 +/- 0.0050 | 5 | 406 | yes |
| `ppbr` | mae | 8.1580 +/- 0.1040 | 5 | 559 | yes |
| `vdss` | spearman | 0.3760 +/- 0.0530 | 5 | 226 | yes |
| `cyp2c9_veith` | auprc | 0.7670 +/- 0.0070 | 5 | 2419 | yes |
| `cyp2d6_veith` | auprc | 0.6980 +/- 0.0030 | 5 | 2626 | yes |
| `cyp3a4_veith` | auprc | 0.8680 +/- 0.0040 | 5 | 2467 | yes |
| `cyp2c9_substrate` | auprc | 0.3880 +/- 0.0200 | 5 | 135 | yes |
| `cyp2d6_substrate` | auprc | 0.6820 +/- 0.0280 | 5 | 135 | yes |
| `cyp3a4_substrate` | auroc | 0.6210 +/- 0.0120 | 5 | 135 | yes |
| `half_life` | spearman | 0.3050 +/- 0.0190 | 5 | 135 | yes |
| `clearance_hepatocyte` | spearman | 0.3310 +/- 0.0350 | 5 | 243 | yes |
| `clearance_microsome` | spearman | 0.5090 +/- 0.0390 | 5 | 221 | yes |
| `ld50` | mae | 0.6430 +/- 0.0020 | 5 | 1478 | yes |
| `herg` | auroc | 0.8550 +/- 0.0080 | 5 | 132 | yes |
| `ames` | auroc | 0.8430 +/- 0.0020 | 5 | 1457 | yes |
| `dili` | auroc | 0.8790 +/- 0.0260 | 5 | 96 | yes |

110 runs, 13,698 tuner trials, 5.7 hours of compute across four parallel processes. The report
this table was generated from is kept at
[docs/official-protocol-report.json](docs/official-protocol-report.json), so the table can be
rebuilt without repeating the run. To repeat it, `admetus benchmark fetch` and then

```bash
admetus benchmark run --all --time-budget 60 --report official.json
```

Five seeds over 22 endpoints is hours of wall clock, so that run can be split across processes, a
subset of endpoints each, and the reports merged.

```bash
python scripts/merge_benchmark_reports.py shard-1.json shard-2.json shard-3.json -o official.json
```

The merge refuses two reports that scored the same endpoint, because picking one of two
measurements is the one thing this project will not do with a number, and it refuses shards whose
seeds, tuning flag, per-fold budget or split-archive digest disagree.

Four things to read with this table:

- **The tuning budget is not the one the published bundles got.** This ran at 60 seconds per
  fold, the held-out table at 240. The two columns therefore differ in training budget as well
  as in split, and neither is a correction of the other.
- **The spread is over seeds, and the seed moves less here than it does on the leaderboard.**
  What it moves is the fold assignment inside the training portion, and through it the
  hyperparameters and the ensemble. It does not resample `train_val` into train and validation.
  The mean is comparable; the standard deviation is narrower than a leaderboard entry's for that
  reason.
- **21 of the 22 are leaderboard-comparable.** `solubility` is not: 1,995 of its 1,997 published
  test rows could be featurized, and a score over 1,995 rows is not a score over 1,997. The two
  that failed are reported rather than dropped quietly.
- **Each seed is tuned inside its own run.** Reusing hyperparameters tuned on this project's own
  split of the full dataset would put the official test compounds inside the search, which is the
  comparison the protocol exists to prevent.

Regenerate both tables with `python scripts/benchmark_tables.py --models-dir models`, which reads
the bundles rather than being typed into: the two READMEs have to carry the same numbers and CI
compares every numeric cell.

### How to read these

- A dataset under 600 rows carries `low_confidence` in its record, and its interval shows why:
  `carcinogens` is 0.8164 with a 95% interval from 0.5499 to 0.9753 over 56 test rows.
- `cyp2c9_substrate` and `cyp2d6_substrate` are AUPRC on 134 rows with few positives; read the
  interval, not the point.
- The held-out column is a held-out-**row** score, not a held-out-molecule score. Nothing is
  deduplicated, so a molecule published twice can sit on both sides: 26 of Caco-2's 182 test
  rows share a feature vector with a training row.
- A cross-validation score is not performance, and the two disagree at all 29 endpoints. The
  pooled out-of-fold score is the more favourable of the two at 6 of them -- by 0.1847 on
  `cyp2d6_substrate`, 0.7128 out of fold against 0.5282 held out -- and the less favourable at
  the other 23, with a median absolute gap of 0.028. It is the pessimistic one more often
  because it is one booster per row, while the shipped prediction is the mean of all three.
  Either way it selected the model, so it is recorded as biased and reported nowhere.

The engineering measurements -- throughput, memory, what each removed stage cost -- are in
[docs/benchmark.md](docs/benchmark.md).

## Configuration

One feature space, for every endpoint: Morgan radius 6 over 2,048 bits concatenated with the
2- and 3-point pharmacophore signature, 89,852 columns. There is nothing to choose and no flag
to choose it with.

Two things still follow from dataset size, and neither touches the feature space: how many folds
the training portion can support, and whether a dataset is too small for its metric to be read as
a point estimate (`low_confidence`).

| Flag | Default | What it changes |
|---|---|---|
| `--folds` | 3 | Folds over the training portion, and so ensemble members |
| `--time-budget` | 900 | Wall-clock cap for tuning **one fold**, in seconds |
| `--seed` | 0 | The holdout partition and the tuner's sampler |
| `--jobs` | 0 | LightGBM threads; 0 lets LightGBM decide |

## Limitations

- **Research use.** These models are fitted to public ADMET measurements and are useful for
  triage and ranking. They are not a substitute for an assay, and nothing here has been validated
  for clinical or regulatory decisions.
- **Models are trained with a fixed 240-second-per-fold tuning budget.** A longer budget may
  find better parameters at some endpoints; the published bundles are what that budget reached.
- **2D only.** No conformer generation, so stereochemistry is invisible to the model. Enantiomers
  receive identical predictions.
- **The held-out score is a held-out-row score, not an unseen-structure score.** Rows are split as
  published, duplicates and all, as the reference implementation does. So a molecule can appear on
  both sides: on Caco-2 at seed 0, **26 of the 182 test rows have a feature vector identical to a
  training row**. Read the number as "how well it does on rows it was not fitted on", which is
  what the reference measures, and not as "how well it does on chemistry it has never seen".
- **No applicability-domain flag.** There was one; measured, it carried no information at 16 of
  the 29 endpoints, so it was removed rather than left looking like a safeguard. Nothing in the
  output says whether a molecule resembles the training set, so a caller working outside
  drug-like chemistry has to judge that themselves.
- **No prediction intervals.** There were conformal ones; they over-covered at 8 of 9 regression
  endpoints by enough to be useless. `<key>_ens_sd` is what is left, and it is a disagreement
  measure, not an error bar.
- **Probabilities are not calibrated.** A classification column is LightGBM's own probability.
  Calibrating it was tried and removed: fitted on out-of-fold predictions, Platt's slope came out
  at -37.6 on `carcinogens` and inverted the ranking.
- **The cross-validation score is biased** and is recorded as such. Only the held-out numbers are
  reported.
- **Small datasets.** Four endpoints have fewer than 600 compounds, so their test sets are under
  120 molecules and their metrics have wide intervals. They are flagged `low_confidence`.
- **The automatic tuner owns the search space.** Its `feature_fraction` grid starts at 0.4, which
  is high for a very sparse binary matrix, and it disables LightGBM's own rare-column filter.
  Nothing compensates for that any more: the explicit column pruning that fact once justified was
  removed, because the reference implementation does not prune and following it measured better.
  [docs/benchmark.md](docs/benchmark.md) says which of those runs may be compared with which.

## Development

```bash
uv sync --all-extras
```

```bash
uv run ruff check . && uv run pytest
```

The test suite needs no network: datasets are fetched rather than vendored, and the tests use
fixtures. Tests marked `slow` train small models and exercise the tuner.

```bash
uv run pytest -m 'not slow'
```

The two READMEs are checked against each other -- the heading outline, the commands in the code
blocks, the links and every numeric cell of the tables.

```bash
python scripts/check_readme_pair.py
```

The accuracy tables above are generated from the bundles rather than edited by hand.

```bash
python scripts/benchmark_tables.py --models-dir models --official docs/official-protocol-report.json
```

## Contributing

Issues and pull requests are welcome. Two house rules explain most of what a review here will ask
for, so they are worth knowing before opening either.

**The reference implementation is the specification.** `models.py` and the `Carcinogens_Lagunin`
notebook define the featurization, the split, the ensemble and the outputs. Anything beyond them
is an addition, and an addition has to be asked for and then measured to be worth keeping. None of
the review findings on the first branch were in the featurize-train-predict path; all of them were
in layers added on top of it, and several of those layers are gone again.
[docs/benchmark.md](docs/benchmark.md) records what each one cost.

**A number that was not measured does not go in.** The accuracy tables are generated from the
bundles, both READMEs carry the same numbers, and CI compares every numeric cell. No estimates, no
placeholders, and no gap filled with a plausible figure.

Then the practical rules:

- Both READMEs change together, and `scripts/check_readme_pair.py` is what checks it.
- No test may touch the network. Datasets are fetched, not vendored, and tests use fixtures.
- A test asserting current behaviour is a contract. If a change makes one fail, decide whether the
  behaviour or the test is wrong, and say which in the commit message.
- `ruff` with a 120-column line length, and commit messages as `<type>: <description>`.
- A bug report travels best with the exact command, the output of `admetus doctor --json`, and the
  platform and Python version.

## Citation

If Admetus contributes to published work, cite the software and the datasets the models were
trained on. Each dataset has its own citation, listed in
[docs/data-sources.md](docs/data-sources.md).

```bibtex
@software{admetus,
  title = {Admetus: ADMET property prediction from SMILES},
  author = {ytworks},
  year = {2026},
  url = {https://github.com/ytworks/Admetus}
}
```

## References

Data comes from Therapeutics Data Commons, retrieved from Harvard Dataverse. Dataset sources,
citations and licenses are listed in [docs/data-sources.md](docs/data-sources.md); most are
CC BY 4.0.

- Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery
  and Development*, NeurIPS 2021. [arXiv:2102.09548](https://arxiv.org/abs/2102.09548)
- Huang et al., *Artificial intelligence foundation for therapeutic science*, Nature Chemical
  Biology, 2022. [doi:10.1038/s41589-022-01131-2](https://doi.org/10.1038/s41589-022-01131-2)
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019.
  [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
- Rogers and Hahn, *Extended-Connectivity Fingerprints*, Journal of Chemical Information and
  Modeling, 2010.
- [RDKit](https://www.rdkit.org/) for cheminformatics, including the 2D pharmacophore signatures.

## License

Apache-2.0. See [LICENSE](LICENSE). The published model bundles are trained on the datasets listed
in [docs/data-sources.md](docs/data-sources.md), which carry their own licenses.
