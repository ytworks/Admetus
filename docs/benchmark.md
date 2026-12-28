# Benchmarks

Everything here is measured, not estimated. Reproduce the featurization numbers with
`scripts/bench_featurize.py` and the accuracy tables with
`scripts/benchmark_tables.py`. The feature-set study that used to be named here went
with the feature-set machinery: there is one feature space now, so there is nothing
to study.

Measurement host, as `sysctl` reports it: Apple M6 (arm64), 12 cores in three
performance levels (2 + 4 + 6), 16 GB RAM, macOS, Python 3.12.15, RDKit 2026.09.2,
NumPy 2.5.5. The earlier version of this line said 10 cores and Python 3.12.13,
neither of which this machine has.

## Accuracy

Per-endpoint numbers live in the READMEs' benchmark section, not here, so there is one
copy to keep right: `scripts/benchmark_tables.py` generates them from the bundles and
CI compares every numeric cell between the two documents. What is here is the
engineering measurement and the cost of each thing that was removed.

## What the additions cost, measured

The pipeline was built as the reference implementation plus a series of additions,
each with a plausible argument behind it and none of them requested. Two of them were
measured on identical predictions, which is the only comparison that isolates an
effect; the rest are recorded as separate runs, because their evaluation compounds
differ and subtracting across them would attribute a split change to a model change.

**On identical predictions.** Held-out ROC-AUC for `carcinogens`, random seed-0
holdout, 56 test rows, from one trained model:

| | ROC-AUC |
|---|---|
| Raw ensemble mean | **0.7506** |
| After the Platt calibrator | **0.2494** |

That is the same numbers through two output paths, so the 0.50 is the calibrator and
nothing else. 0.2494 is 1 - 0.7506, the signature of a reversed ranking.

**Separate runs, separate evaluation sets.** These are not differences; each row is
its own run and the compounds scored are not the same:

| Run | Evaluation set | ROC-AUC |
|---|---|---|
| Calibration + pruning + scaffold-grouped split | scaffold holdout, 55 rows | 0.249 |
| Calibration removed, pruning and scaffold split kept | scaffold holdout, 55 rows | 0.751 |
| Reference implementation followed: random holdout, no pruning, per-fold tuning | random seed-0 holdout, 56 rows | 0.885 |
| The shipped `models-v0.1.0` bundle, same pipeline at a 240s-per-fold budget | random seed-0 holdout, 56 rows | 0.901 |
| *The reference implementation's own figure* | *its own holdout, 56 rows* | *0.865* |

The first two share an evaluation set and so can be compared with each other; the
third cannot be subtracted from either. The fourth is the bundle that ships, on the
same evaluation set as the third and differing from it only in tuning budget -- which
is also the reason the two are not the same number. The README quotes this endpoint's
AUPRC, 0.8164, because AUPRC is its registered metric; ROC-AUC is used here only
because it is what the earlier rows were measured in.

What the table supports is that the finished pipeline reaches the reference's figure,
and that the calibrator alone cost half of ROC-AUC on the predictions it was applied
to.

### How a calibrator inverts a ranking

Platt scaling fits `sigmoid(a*x + b)` with the slope unconstrained. On `carcinogens`
it fitted `a = -37.6`: a monotonically *decreasing* function, which reverses the
order of every prediction. Held-out ROC-AUC went from 0.7506 on the raw ensemble mean
to 0.2494 after calibration -- which is 1 - 0.7506, the signature of a flip.

It happens because the calibrator is fitted on out-of-fold predictions. A fold model
that early-stopped at one round can be anti-correlated with its own validation rows,
and on that data a flip genuinely is the better fit. The project already had a rule
that a calibrator costing more than a small tolerance of the endpoint's metric is
rejected -- but that rule is checked on the same out-of-fold data, where the flip
scores as an improvement.

### How a sorted file becomes a single-class fold

`random_holdout` sorted the indices `train_test_split` returns. `cv_folds` cuts
contiguous blocks, so file order decided fold membership, and these dataset files are
sorted by label. On `bioavailability`:

| | fold 0 | fold 1 | fold 2 |
|---|---|---|---|
| Positive rate, indices sorted | 35% | **100%** | 94% |
| Positive rate, shuffled order kept | 74% | 80% | 74% |

A validation fold that is entirely positive has `binary_error` minimal at iteration
one, so the model stops there. Held-out ROC-AUC was 0.5121 against the reference's
0.6867.

### The others

* **The applicability-domain flag** was uninformative at 16 of 29 endpoints: a flat
  similarity-to-error curve collapsed `dili`'s threshold to 0.0139, so it reported
  water as in-domain.
* **Conformal prediction intervals** over-covered at 8 of 9 regression endpoints,
  median 97.0% against a nominal 90%. Aspirin's Caco-2 interval was [-17.44, 8.18]
  on labels spanning -7.76 to -3.51.
* **Scaffold-grouped splitting** leaked: grouping by input string rather than
  standardized structure put 9 of 129 held-out hERG molecules in a training
  scaffold. Two full retrains went into fixing something that should not have
  existed.
* **Per-endpoint feature-set selection** chose three overrides from a study whose
  baseline was the registry it was deciding, so adopting an override made it its own
  baseline and the study could not re-derive its own earlier answer.

The pattern across three rounds of review is the measurement worth keeping: **of 25
findings, none were in the featurize-train-predict path.** All of them were in these
additions or in the machinery built to support them.

## Feature space widths

Verified against `SigFactory.GetSigSize()` and pinned in `tests/unit/test_chem_spec.py`.

| feature set  | Morgan            | pharmacophore          | total  |
|--------------|-------------------|------------------------|--------|
| `morgan`     | r=2, 2048 bits    | none                   | 2,048  |
| `morgan_p2`  | r=6, 2048 bits    | 2-point, 324 bits      | 2,372  |
| `morgan_p23` | r=6, 2048 bits    | 2+3-point, 87,804 bits | 89,852 |

The pharmacophore widths follow from RDKit's `BaseFeatures.fdef` (8 feature families)
and 9 topological distance bins: 2-point is C(9,2)=36 family pairs x 9 bins = 324, and
3-point adds C(10,3)=120 family triples x 9^3=729 bin triples = 87,480.

Enabling `trianglePruneBins` would give 75,204 bits. It is not used, so the widths stay
constants the tests can assert.

## Fingerprint cost per molecule

Morgan is negligible: **7-50 microseconds**, three orders of magnitude below the
pharmacophore block. The pharmacophore signature dominates, and its 3-point term grows
steeply with the number of detected features, hence with molecule size.

| heavy atoms | `morgan_p23` | `morgan_p2` | on-bits (p23) |
|-------------|--------------|-------------|---------------|
| 11          | 0.4 ms       | 0.22 ms     | 33            |
| 21          | 2.3 ms       | 0.57 ms     | 253           |
| 31          | 8.4 ms       | 1.04 ms     | 616           |
| 41          | 21.5 ms      | 1.72 ms     | 884           |
| 51          | 44.5 ms      | 2.56 ms     | 985           |
| 71          | 132.8 ms     | 4.77 ms     | 1,019         |

`morgan_p2` is both 37x narrower and 10-30x cheaper, because skipping the 3-point
enumeration removes the cubic term. That matters for datasets small enough that the
full space is overkill anyway.

## End-to-end featurization throughput

A combinatorial drug-like library (1,200 molecules, 18-32 heavy atoms, median 25),
`morgan_p23`, spawn pool, batches of 64:

| workers | throughput   | note                                    |
|---------|--------------|-----------------------------------------|
| 1       | 342 mol/s    | 2.93 ms/molecule                        |
| 4       | 993 mol/s    | includes pool startup                   |
| 9       | 1,375 mol/s  | includes pool startup                   |

**100,000 unique molecules project to roughly 1.2 minutes** at 9 workers. Mean non-zeros
per molecule is **426**, so a 10,000-row chunk holds about 4.3 million non-zeros rather
than the 25 million a 2,500-non-zero assumption would predict.

Re-measured after standardization was removed, and the table above replaces the
previous one (268 / 751 / 848 mol/s at 3.73 ms per molecule, projecting 2 minutes).
Standardization was in the per-molecule path when those were taken, so the old numbers
described work this pipeline no longer does. Two consecutive runs on an idle machine
agreed to within 1%; the figures above are the second.

Speedup saturates near 4x rather than 9x for two reasons: six of the twelve cores are
efficiency cores running pure-Python work at roughly 40% of a performance core, and
pool startup (RDKit import plus `SigFactory.Init()`, 1.5-3.5 s per worker) is a visible
share of a 1,200-molecule run. Both argue for one pool per process rather than one per
chunk, and for falling back to in-process work on small inputs.

## Prediction throughput and memory

Measured on 2026-12-28 with the published `models-v0.1.0` bundles. The wall
clock includes starting the CLI, reading the CSV, loading the models, generating
features, predicting and writing the output and report. These are single runs
after the test jobs finished. Shorter runs are especially sensitive to system load.

| Input | Endpoints | Workers | Wall clock | Parent RSS | Process tree RSS |
|---|---|---|---|---|---|
| 3 molecules (aspirin, caffeine, ibuprofen) | 29 | in-process | 3.167 s | 661 MiB | 661 MiB |
| First 1,000 AMES rows | 29 | in-process | 5.633 s | 648 MiB | 648 MiB |
| 9,982 AqSolDB rows | 29 | 8 | 15.297 s | 682 MiB | 1,469 MiB |
| First 1,000 AMES rows | 1 (`dili`) | in-process | 3.297 s | 230 MiB | 230 MiB |

The AqSolDB run processed **653 input rows per second**. With automatic worker
selection, each chunk with fewer than 2,000 distinct uncached input strings
runs in the parent. Larger chunks can start a pool, which later chunks reuse.
A positive `--jobs` overrides that decision. The worker counts above come from
the debug log.

The RSS columns give the maxima of separate samples of the CLI process and
the sum for that process and its descendants. The sampler reads `ps` with
a 50 ms wait between samples. It can miss short peaks, and summing RSS counts
shared pages once per process. A parent-only measurement understates the
memory involved in parallel runs.

Two of the 9,982 AqSolDB molecules fail to parse -- `CC1=CC=C[NH+2]([O-])[CH-]1` and
`O=C(O)C1=C[NH+2]([O-])[CH-]C=C1` -- and are reported with a reason rather than substituted.
Both are in the benchmark group's published `test.csv` and neither is in `train_val.csv`, which is
why `solubility` is the one row of the official protocol table that is not leaderboard-comparable:
1,995 of 1,997 test rows scored.

With the pinned data under `data/raw` and the bundles under `models`, run

```bash
python scripts/bench_predict.py
```

## Training comparisons

### Results on 2026-12-28

The [comparison tables](training-comparison.md) cover all 22 official endpoints.
The [run records](training-comparison.json) include the settings, per-seed scores,
range checks, trial counts and stopping rounds. All 255 runs finished, with
completed tuning trials in all 765 folds. The two unparseable test rows for
`solubility` remain excluded. Its reference score covers 1,995 of 1,997 rows.

* **PK regression.** `log10_safe` improved Spearman in all five seeds for each
  of the four endpoints and reduced negative predictions from 168 to zero across
  those runs. MAE fell for all four. RMSE also fell for `vdss` and `half_life`,
  but rose for both clearance tasks. Review the larger errors on those tasks
  before choosing a transform for uses that require accurate absolute values.
* **Classification.** `binary_logloss` met the criteria below for `bbb` and
  `herg` (four wins each) and `dili` (five wins). Keep `binary_error` as the
  general default. For example, on `ames` four small gains were outweighed by
  the loss on seed 4.
* **Repeated structures.** None of the 12 grouping experiments passed the
  criteria. Keep the published rows. The separate `ppbr` reference had a mean
  MAE of 8.170 percentage points and 44 out-of-range predictions over five seeds.

The reference scores here come from fresh runs at the same budget as the
candidates. The wall-clock limit allows the number of trials to vary with
system load. The published model bundles and leaderboard report are unchanged.

Regenerate the tables from the saved measurements without training again.

```bash
python scripts/compare_training.py --render docs/training-comparison.json > docs/training-comparison.md
```

### Protocol

Run `python scripts/compare_training.py --workers 6` with the training extra
and verified official splits. The script uses a fresh study per fold and
one LightGBM thread per worker. It checkpoints completed seeds under
`build/training-comparison/`. Running the same command again reuses those
records if settings, versions and data agree. A changed setup requires a
different `--work-dir`. The script writes a separate `report.json` and
`comparison.md` and never publishes bundles.

Every reference run uses the published split, seeds 1–5, three folds and
60 seconds of tuning per fold. Each comparison changes one choice.

* For `vdss`, `half_life`, `clearance_hepatocyte` and `clearance_microsome`,
  fit a log floor on each fold's training rows. Invert predictions before
  averaging them and score on the published scale.
* For all 13 official classification tasks, compare tuning and stopping on
  `binary_logloss` with `binary_error`. Keep the binary objective and report
  AUROC and average precision. `tox21_nr_ar` and `carcinogens` lack official splits.
* When canonical structures repeat in `train_val`, compare keeping every row
  with taking group medians for regression or keeping one row per consistent
  classification group and dropping conflicting groups. Never alter the test
  rows. For `ppbr`, keep all rows because the official files omit species,
  and count predictions outside 0–100% alongside MAE.

A recommendation requires complete scoring, a better unrounded mean on the
registered metric and improvement in at least four paired seeds. PK candidates
must also produce zero negative predictions. If any fold in either arm ran
without a completed tuning trial, defer that recommendation. The table counts
how often the tuner rebuilt a booster. These are screening criteria.
The seeds share a test set, so wins do not establish statistical significance.
The production defaults stay fixed.

## Why there is no vendored fast pharmacophore path

`rdkit.Chem.Pharm2D` is pure Python, so it holds the GIL throughout, and a profile of a
21-heavy-atom molecule (3.8 ms per call) shows where the time goes:

| cost | site |
|------|------|
| 63% cumulative | `Generate._ShortestPathsMatch` (12,090 calls) |
| 36% cumulative | `SigFactory.GetBitIdx` -> `_findBinIdx`, including a linear `list.index` scan (10,650 calls) |
| 10% | one-off feature detection per molecule |

Memoizing `GetBitIdx` and converting the distance matrix to nested Python lists would
plausibly give 1.5-2x. Against a measured 1.2 minutes per 100,000 molecules that does
not justify vendoring and maintaining a copy of RDKit's generator, which would silently
diverge from upstream. The profile is recorded here so the decision can be revisited if
a real workload shows otherwise.

## There is one feature space, and it is not chosen

Every endpoint is featurized the same way: a radius-6 Morgan fingerprint over 2,048
bits concatenated with the 2- and 3-point pharmacophore signature, 89,852 columns.
This is the reference implementation's featurization, which takes no account of
dataset size -- its own notebook runs the full space on 280 compounds.

What used to be here: three presets, a rule that picked between them below and above
1,000 rows, three measured per-endpoint overrides, and a 174-run study that chose
them. None of it was asked for. It is also the layer that produced the most
embarrassing finding of the review: the study compared each candidate against
whatever the registry currently said, so adopting an override made it its own
baseline and a rerun could not re-derive the earlier decision. The scores behind the
overrides were measured on a scaffold split that no longer exists either.

The measurements that remain useful are the ones about the space itself rather than
about choosing between spaces: the block widths below, the per-molecule cost, and the
throughput. Those are unchanged.

## Column pruning and slicing

Measured on a 10,000-row by 89,852-column matrix with 4.26 million non-zeros
(the measured mean of 426 non-zeros per molecule), narrowing to a 20,000-column basis:

| operation | time |
|-----------|------|
| `matrix[:, kept]` (scipy column indexing) | 11.5 ms |
| reindexing `indices`/`indptr` by hand     | 20.7 ms |

Serving all 29 endpoints from one raw matrix therefore costs about **330 ms per
10,000-row chunk**, roughly 3% of the time that chunk takes to featurize. scipy's
own indexing is the faster of the two, so `apply_basis` uses it and the featurizer
stays simple: there is no shared intermediate basis, and each endpoint's matrix is
sliced from the raw one on demand.

