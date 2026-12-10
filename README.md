# Admetus

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)

**English** | [日本語](README.ja.md)

Admetus predicts ADMET properties from SMILES. It trains one LightGBM fold ensemble per public
dataset, over a Morgan fingerprint concatenated with a 2D pharmacophore signature, and serves them
through a command line built for programs rather than people: self-describing, non-interactive,
with stable exit codes.

Give it a CSV with a SMILES column and it appends prediction columns, leaving every other column
byte for byte as it found them.

> **Status: version 0.1.** Trained bundles for all 29 endpoints are published as the
> [`models-v0.1.0`](https://github.com/ytworks/Admetus/releases/tag/models-v0.1.0) release;
> `admetus models pull --all` installs them, verifying every archive. Interfaces may still
> change.

- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [CLI reference](#cli-reference)
- [Output columns](#output-columns)
- [Endpoints](#endpoints)
- [Benchmark](#benchmark)
- [OpenADMET](#openadmet)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Development](#development)
- [References](#references)
- [License](#license)

## Features

- **29 endpoints**, one model per public dataset. The 22 datasets of the Therapeutics Data Commons
  ADMET benchmark group, plus 7 further public ADMET datasets.
- **A second source.** `admetus openadmet` serves 46 more endpoints, trained the same way on
  the OpenADMET data-catalogs depositions, with its own registry and models directory.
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
badly so. `docs/benchmark.md` records what each cost.

## Requirements

- Python 3.12 or 3.13
- An OpenMP runtime. LightGBM's wheels link against one but do not ship it, so without it the
  first prediction fails with a `dlopen` error that explains nothing. `admetus doctor` names the
  fix.
- macOS (arm64 or x86_64) or Linux (amd64 or arm64)
- About 3 GB of memory for a prediction run over all endpoints

## Installation

On macOS, install the OpenMP runtime first.

```bash
brew install libomp
```

On Debian or Ubuntu.

```bash
sudo apt-get install -y libgomp1
```

Then install the package.

```bash
uv pip install -e '.[train]'
```

Check that the install can actually predict.

```bash
admetus doctor
```

### Docker

The image carries the OpenMP runtime, so nothing else is needed.

```bash
docker run --rm -v "$PWD:/data" ghcr.io/ytworks/admetus:latest endpoints
```

Prediction needs the bundles too. The image reads them from `/models`, so mount the
directory that holds them; mounting only `/data` leaves `/models` an empty volume and
the run cannot find a model.

```bash
docker run --rm -v "$PWD:/data" -v "$PWD/models:/models" ghcr.io/ytworks/admetus:latest predict -i /data/in.csv -o /data/out.csv --endpoint dili
```

## Quickstart

List what can be predicted, and which models are present.

```bash
admetus endpoints
```

Fetch a dataset and train a model for it. Each dataset's digest is pinned in the registry, so a
file that does not match is refused rather than adopted.

```bash
admetus data fetch --endpoint dili
```

```bash
admetus train --endpoint dili --time-budget 600
```

Predict for a single structure, without a file.

```bash
admetus predict --smiles 'CC(=O)Oc1ccccc1C(=O)O' --endpoint dili --json
```

Predict for a CSV, appending columns and writing a report.

```bash
admetus predict -i compounds.csv -o predicted.csv --endpoint dili --report report.json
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

Package local bundles for a release, and install a published one.

```bash
admetus models package --out dist/models
```

```bash
admetus models pull --all
```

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
`ADMETUS_JOBS`. The second source reads its own: `ADMETUS_OPENADMET_MODELS_DIR` and
`ADMETUS_OPENADMET_DATA_DIR`, defaulting to a directory beside the first source's rather
than inside it.

## Output columns

Three columns per endpoint by default, appended at the end of the row.

| Column | Meaning |
|---|---|
| `<key>` | The prediction: the mean across the fold models. LightGBM's own probability for classification, **not** calibrated, or a value on the published scale for regression |
| `<key>_ens_sd` | Disagreement across the fold ensemble. On a log-scale endpoint this is named `<key>_sd_log10`, because a standard deviation of log values is not a standard deviation in the published unit |

One further column, `admetus_error`, carries the reason when a molecule could not be used.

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

29 endpoints. The 22 marked official are the datasets of the Therapeutics Data Commons ADMET
benchmark group.

| Area | Endpoints |
|---|---|
| Absorption | `caco2`, `pampa`, `hia`, `pgp`, `bioavailability` |
| Distribution | `lipophilicity`, `solubility`, `bbb`, `ppbr`, `vdss` |
| Metabolism | `cyp1a2_veith`, `cyp2c9_veith`, `cyp2c19_veith`, `cyp2d6_veith`, `cyp3a4_veith`, `cyp2c9_substrate`, `cyp2d6_substrate`, `cyp3a4_substrate` |
| Excretion | `half_life`, `clearance_hepatocyte`, `clearance_microsome` |
| Toxicity | `ld50`, `herg`, `herg_karim`, `ames`, `dili`, `carcinogens`, `skin_reaction`, `tox21_nr_ar` |

`admetus endpoints --json` gives the full description of each, including units, metric, the output
columns it adds, and whether a model is available locally.

Three things worth knowing before reading several columns together:

- `herg` and `herg_karim` are different curations of the same assay with substantial compound
  overlap. Their two columns are not independent evidence. For prediction prefer `herg_karim`,
  which is 20 times larger; for comparison with the published leaderboard use `herg`.
- The five CYP inhibition panels come from the same screening library, so their errors and
  domain flags are correlated.
- `tox21_nr_ar` is one assay, the androgen receptor, not general toxicity.

## Benchmark

Every number below was measured by a run this repository can reproduce. None is an estimate,
and no gap is filled.

### Held out, on the random 20%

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

Trained with `admetus train --all --time-budget 240`, which is 240 seconds of tuning per fold,
so 12 minutes per endpoint. Reproduce one row with
`admetus train --endpoint dili --time-budget 240` and read it back with `admetus evaluate`.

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

### Against the published leaderboard

The table above is this project's own run of the official protocol. What it is
comparable *to* is the TDC leaderboard, so here it is, for every endpoint where a
published entry exists. The leaderboard rows are cited from
[tdcommons.ai](https://tdcommons.ai/benchmark/admet_group/overview/), not measured
here.

| | Caco2 | Lipo | AqSol | PPBR | CYP2C9 | CYP2D6 | CYP3A4 | hERG | AMES | DILI |
|---|---|---|---|---|---|---|---|---|---|---|
| Metric | MAE | MAE | MAE | MAE | AUPRC | AUPRC | AUPRC | AUROC | AUROC | AUROC |
| **Admetus** | **0.322** | **0.592** | **0.941** | **8.158** | **0.767** | **0.698** | **0.868** | **0.855** | **0.843** | **0.879** |
| Leaderboard 1st | 0.256 | 0.456 | 0.741 | 7.440 | 0.859 | 0.790 | 0.916 | 0.880 | 0.871 | 0.956 |
| Leaderboard 3rd | 0.276 | 0.470 | 0.775 | 7.660 | 0.829 | 0.723 | 0.902 | 0.874 | 0.869 | 0.919 |
| Gap to 1st | +0.066 | +0.136 | +0.200 | +0.718 | -0.092 | -0.092 | -0.048 | -0.025 | -0.028 | -0.077 |

**Admetus is behind on all ten, and behind third place on all ten.** The closest are
hERG and AMES, a little under 0.03; the furthest is solubility, where the MAE is 27%
higher than the best entry. The leading entries are graph networks and pretrained
models -- MapLight + GNN, MiniMol, ContextPred, Chemprop -- against a Morgan
fingerprint concatenated with a 2D pharmacophore signature under LightGBM.

`solubility` is the one row that is not strictly like-for-like: 1,995 of its 1,997
published test rows could be featurized, so the two columns are not over the same
compounds. It is marked `no` in the comparability column above for that reason.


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

## OpenADMET

A second set of models, trained by the same pipeline on the
[OpenADMET `data-catalogs`](https://github.com/OpenADMET/data-catalogs) depositions
and served by `admetus openadmet`. **46 endpoints, 152,978 labelled rows.**

The two sets are kept apart on purpose. Separate registry, separate models
directory, separate manifests, and endpoint keys that are disjoint by test. A bundle
records which source it came from and is refused in the other's directory, so a
`herg` column can never mean one assay in one run and another in the next.

```bash
admetus openadmet endpoints
admetus openadmet data fetch --all
admetus openadmet train --all --time-budget 240
admetus openadmet predict -i molecules.csv -o out.csv --all
```

Reading these datasets needs the training extra, because they are parquet:
`pip install 'admetus[train]'`. The inference path is unchanged — `loader` is not
imported by `predict`, so `pyarrow` is a lazy import and `uvx admetus predict` stays
as small as it was.

Where the data comes from, what was left out of it and why, and what the deposition
guidelines promise that the files do not deliver, are in
[docs/data-sources.md](docs/data-sources.md).

### Held out, on the random 20%

| Endpoint | Task | Metric | Held-out | 95% CI | n | Spearman |
|---|---|---|---|---|---|---|
| `caco2_papp_all` | regression | mae | 9.3136 | [8.5025, 10.2525] | 1099 | 0.6200 |
| `caco2_papp_ab` | regression | mae | 0.4157 | [0.3898, 0.4406] | 778 | 0.6961 |
| `caco2_papp_ba` | regression | mae | 0.3623 | [0.3234, 0.4008] | 339 | 0.6063 |
| `mdck_papp_ab` | regression | mae | 5.6741 | [5.0065, 6.4431] | 303 | 0.6973 |
| `mdck_papp_all` | regression | mae | 7.8606 | [6.6319, 9.6160] | 416 | 0.6018 |
| `mdck_papp_ba` | regression | mae | 9.9125 | [7.7443, 12.3950] | 95 | 0.7851 |
| `logd` | regression | mae | 0.4993 | [0.4853, 0.5138] | 5285 | 0.8794 |
| `ppb_human` | regression | mae | 0.3747 | [0.3549, 0.3954] | 1001 | 0.7752 |
| `ppb_mouse` | regression | mae | 0.3789 | [0.3425, 0.4156] | 343 | 0.7268 |
| `ahr_ec50` | regression | mae | 0.6991 | [0.5331, 0.9195] | 61 | 0.7133 |
| `car_ec50` | regression | mae | 0.5668 | [0.3851, 0.7705] | 29 | 0.6237 |
| `fxr_ec50` | regression | mae | 0.4004 | [0.3705, 0.4321] | 586 | 0.8144 |
| `lxr_alpha_ec50` | regression | mae | 0.4045 | [0.3458, 0.4628] | 135 | 0.7245 |
| `pxr_ec50` | regression | mae | 0.4217 | [0.3614, 0.4828] | 131 | 0.7162 |
| `vdr_ec50` | regression | mae | 0.8387 | [0.6462, 1.0498] | 41 | 0.7924 |
| `ahr_ic50` | regression | mae | 0.7121 | [0.4521, 1.0200] | 21 | 0.4662 |
| `cyp1a2_ic50` | regression | mae | 0.4876 | [0.4449, 0.5346] | 314 | 0.7185 |
| `cyp2b6_ic50` | regression | mae | 0.5357 | [0.4267, 0.6537] | 42 | 0.2698 |
| `cyp2c19_ic50` | regression | mae | 0.4321 | [0.3882, 0.4785] | 316 | 0.5149 |
| `cyp2c8_ic50` | regression | mae | 0.4462 | [0.3632, 0.5367] | 92 | 0.4758 |
| `cyp2c9_ic50` | regression | mae | 0.4185 | [0.3872, 0.4515] | 564 | 0.5930 |
| `cyp2d6_ic50` | regression | mae | 0.4768 | [0.4416, 0.5143] | 589 | 0.6554 |
| `cyp3a4_ic50` | regression | mae | 0.3876 | [0.3666, 0.4087] | 1089 | 0.7169 |
| `fxr_ic50` | regression | mae | 0.4210 | [0.3369, 0.5178] | 75 | 0.7209 |
| `herg_ic50` | regression | mae | 0.3876 | [0.3719, 0.4045] | 1916 | 0.7335 |
| `lxr_alpha_ic50` | regression | mae | 0.4992 | [0.4248, 0.5772] | 95 | 0.8617 |
| `pxr_ic50` | regression | mae | 0.4236 | [0.3108, 0.5456] | 42 | 0.7898 |
| `vdr_ic50` | regression | mae | 0.3059 | [0.2320, 0.3938] | 72 | 0.9264 |
| `cyp2c9_ki` | regression | mae | 0.5785 | [0.4210, 0.7616] | 26 | 0.7159 |
| `cyp2d6_ki` | regression | mae | 0.6394 | [0.4477, 0.8501] | 24 | 0.5167 |
| `cyp3a4_ki` | regression | mae | 0.8623 | [0.4729, 1.3402] | 32 | 0.5705 |
| `herg_ki` | regression | mae | 0.3747 | [0.3350, 0.4141] | 297 | 0.7992 |
| `lxr_alpha_ki` | regression | mae | 0.5535 | [0.4345, 0.6717] | 54 | 0.2472 |
| `ahr_permissive` | regression | mae | 0.6629 | [0.5422, 0.7933] | 84 | 0.6708 |
| `car_permissive` | regression | mae | 0.6503 | [0.5090, 0.8067] | 46 | 0.4878 |
| `cyp1a2_permissive` | regression | mae | 0.4023 | [0.3869, 0.4178] | 2229 | 0.6278 |
| `cyp2c9_permissive` | regression | mae | 0.4160 | [0.3995, 0.4331] | 2157 | 0.4790 |
| `cyp2d6_permissive` | regression | mae | 0.4539 | [0.4345, 0.4742] | 1762 | 0.5377 |
| `cyp3a4_permissive` | regression | mae | 0.3410 | [0.3303, 0.3527] | 3279 | 0.6159 |
| `fxr_permissive` | regression | mae | 0.3879 | [0.3625, 0.4154] | 655 | 0.8579 |
| `herg_permissive` | regression | mae | 0.3901 | [0.3746, 0.4060] | 2282 | 0.7331 |
| `lxr_alpha_permissive` | regression | mae | 0.4541 | [0.4108, 0.5003] | 242 | 0.7641 |
| `pxr_permissive` | regression | mae | 0.4378 | [0.3922, 0.4870] | 191 | 0.6971 |
| `vdr_permissive` | regression | mae | 0.4338 | [0.3558, 0.5113] | 111 | 0.9352 |
| `ahr_tox21` | regression | mae | 0.4458 | [0.4130, 0.4791] | 604 | 0.3158 |
| `pxr_tox21` | regression | mae | 0.3132 | [0.2845, 0.3416] | 667 | 0.5029 |

**The MAE column is in each endpoint's own unit and does not compare across rows.**
Most of these are already on a log scale — pChEMBL, logD, `LogPapp`, `LogUnbound` —
but `caco2_papp_all` and the three `mdck_*` endpoints are published on the linear
`10^-6 cm/s` scale with a long tail, so their MAEs are tens where the others are
tenths. That is the unit, not the model: the Spearman column is scale-free and is
the one to read down. An endpoint flagged *(small dataset)* by
`admetus openadmet endpoints` has fewer than 600 labelled rows, and its interval
should be read rather than its point estimate.

### The PXR challenge, against its published leaderboard

One of these endpoints has a public leaderboard a third party can score against. The
PXR blind challenge published a fixed split and ranked 100 entries by MAE with
Spearman rho beside it.

```bash
admetus openadmet benchmark fetch --endpoint pxr
admetus openadmet benchmark run --endpoint pxr --seeds 5 --time-budget 60 --report pxr.json
```

**What is scored matters, and this project got it wrong at first.** The challenge
unblinded its test set in two parts: Analog Set 1's 253 compounds at the end of phase
1, and Analog Set 2's 260 when it closed. The organisers evaluate the final standings
*strictly on Analog Set 2*. Analog Set 1 was in entrants' hands for the whole final
phase, so it belongs on the training side. Scoring all 513 — as the first version of
this table did — folds 253 rows the entrants could train on into the number and does
not measure what the leaderboard ranks. The run below trains on 4,392 compounds
and scores 260.

| | MAE (lower is better) | Spearman rho |
|---|---|---|
| **Admetus** | **0.5660 +/- 0.0112** | **0.6410 +/- 0.0236** |
| Leaderboard rank 1, `matcha-croissant` | 0.4061 +/- 0.0280 | 0.8269 +/- 0.0280 |
| Leaderboard rank 2, `AIDD-LiLab` | 0.4092 +/- 0.0281 | 0.8245 +/- 0.0283 |
| Leaderboard rank 10, `Rasayan-ai` | 0.4192 +/- 0.0302 | 0.8080 +/- 0.0297 |

**The two `+/-` columns are not the same quantity.** The leaderboard's is a bootstrap
over the scored compounds; the Admetus row's is the population standard deviation over
five seeds, which moves the fold assignment inside the training portion and is
therefore much narrower than a compound bootstrap would be. The comparable figure is
the bootstrap over the same 260 compounds, 2,000 resamples, averaged across the
five seeds: **MAE [0.5050, 0.6297]**. Read that against the leaderboard's interval,
not the seed spread.

**Admetus is well behind, and that is the result.** 0.5660 against 0.4061 is not a
near miss, and the Spearman gap says the ranking is worse too, not just the
calibration. A Morgan fingerprint concatenated with a 2D pharmacophore signature, fed
to LightGBM, is not competitive on this challenge.

The leaderboard rows are cited, not measured here: they are OpenADMET's published
standings, whose tier 1 holds 28 of the 100 entries.

Nothing is hiding the gap and nothing is inflating it. Every one of the 260
published rows was scored. The tuning budget was 60 seconds per fold rather than the
240 the shipped bundles get, which would move the number but not by 0.17 of an MAE.
And those 260 compounds appear in **none** of the four ChEMBL PXR depositions
registered here — zero overlap by standardized InChIKey — so there is no leakage
flattering it either.

Every other endpoint is reported on the random held-out set above. Inventing a split
and printing the score beside a leaderboard would have it read as comparable when it
is not.

### Same property, two curations

Some of these endpoints measure what a TDC endpoint measures, with a different
curation behind it. Where the unit and the metric match, the two are worth putting
side by side — but the test sets are different compounds, so **the columns cannot be
subtracted**. This is a comparison of two datasets under one pipeline, not of two
pipelines.

| Property | OpenADMET endpoint | Held-out | TDC endpoint | Held-out | TDC official protocol |
|---|---|---|---|---|---|
| ChEMBL curation against the AstraZeneca dataset | `logd` | 0.4993 (n=5285) | `lipophilicity` | 0.5167 (n=840) | 0.5920 +/- 0.0070 |
| apical to basolateral, both in log10(cm/s) | `caco2_papp_ab` | 0.4157 (n=778) | `caco2` | 0.3042 (n=182) | 0.3220 +/- 0.0040 |

### What has no comparison

Said plainly rather than filled in. The ChEMBL curations have no published split, so
their numbers are the held-out ones above and nothing stronger. The OpenADMET
ExpansionRx leaderboard is published only as an intermediate checkpoint, with no
per-endpoint breakdown and no formula given for its MA-RAE metric. The Polaris
`antiviral-admet-2025` competition has ended with no published score table and no
split cutoff date, so it cannot be reproduced.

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
- **The cross-validation score is biased** and is recorded as such. Only the held-out numbers are
  reported.
- **Small datasets.** Four endpoints have fewer than 600 compounds, so their test sets are under
  120 molecules and their metrics have wide intervals. They are flagged `low_confidence`.
- **The automatic tuner owns the search space.** Its `feature_fraction` grid starts at 0.4, which
  is high for a very sparse binary matrix, and it disables LightGBM's own rare-column filter. The
  explicit column pruning compensates and is recorded per endpoint.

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

```bash
python scripts/check_readme_pair.py
```

## References

Data comes from Therapeutics Data Commons, retrieved from Harvard Dataverse, and from the
OpenADMET data-catalogs repository, whose depositions derive from ChEMBL and PubChem.
Dataset sources,
citations and licenses are listed in [docs/data-sources.md](docs/data-sources.md); most are
CC BY 4.0.

- Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery
  and Development*, NeurIPS 2021. [arXiv:2102.09548](https://arxiv.org/abs/2102.09548)
- Huang et al., *Artificial intelligence foundation for therapeutic science*, Nature Chemical
  Biology, 2022. [doi:10.1038/s41589-022-01131-2](https://doi.org/10.1038/s41589-022-01131-2)
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019.
  [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
- Bemis and Murcko, *The Properties of Known Drugs. 1. Molecular Frameworks*, Journal of Medicinal
  Chemistry, 1996.
- Rogers and Hahn, *Extended-Connectivity Fingerprints*, Journal of Chemical Information and
  Modeling, 2010.
- [RDKit](https://www.rdkit.org/) for cheminformatics, including the 2D pharmacophore signatures.
- [OpenADMET](https://openadmet.org/) `data-catalogs`, CC BY 4.0, derived from ChEMBL and
  PubChem. The PXR blind challenge split and leaderboard,
  [doi:10.5281/zenodo.21786098](https://doi.org/10.5281/zenodo.21786098).

## License

Apache-2.0. See [LICENSE](LICENSE). The datasets carry their own licenses, listed in
[docs/data-sources.md](docs/data-sources.md).
