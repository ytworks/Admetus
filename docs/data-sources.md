# Data sources

Every model in Admetus is trained on a publicly published dataset. Nothing here is
redistributed: `admetus data fetch` downloads each file at use time from Harvard
Dataverse, where Therapeutics Data Commons publishes them.

# Therapeutics Data Commons

The 29 endpoints of `admetus predict`.

## Licensing

The datasets are licensed by their publishers, not by this project, and Admetus'
Apache-2.0 licence does not extend to them. Therapeutics Data Commons records
them as CC BY 4.0, with most pages phrasing it as "Not Specified. CC BY 4.0". If
you redistribute a dataset, or publish a model trained on one, check the licence
and the primary reference on that dataset's own page rather than relying on this
summary.

Per-dataset primary references are listed on each dataset's page at
<https://tdcommons.ai>. They are not reproduced here, because citing a paper
accurately matters more than citing it conveniently, and the upstream pages are
the authoritative list.

## Citing Therapeutics Data Commons

- Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks
  for Drug Discovery and Development*, NeurIPS 2021.
  <https://arxiv.org/abs/2102.09548>
- Huang et al., *Artificial intelligence foundation for therapeutic science*,
  Nature Chemical Biology, 2022.
  <https://doi.org/10.1038/s41589-022-01131-2>

## Integrity

Each dataset's SHA-256 is pinned in `src/admetus/data/endpoints.yaml`, and a file
that does not match is refused rather than adopted. Being plain about what that
is worth: the publisher does not provide checksums, so the pinned values are the
ones this project observed first. It remains trust on first use. What it buys is
that the trust decision is frozen at a known point and tracked in version
control, instead of drifting silently on every fetch, so a model's recorded
provenance stays true. Taking a revised dataset is deliberate:
`admetus data fetch --accept-upstream-change`.

## Datasets

The table lists the Harvard Dataverse file id each dataset is fetched by, and the
row count after normalization. Normalized counts differ from the raw files
because Admetus filters to one species where a dataset covers several, selects a
single assay column from a wide file, and collapses duplicate structures.

| Endpoint | Dataset | Dataverse id | Task | Rows | Official group |
|---|---|---|---|---|---|
| `caco2` | Caco2_Wang | 4259569 | regression | 906 | yes |
| `pampa` | PAMPA_NCATS | 6695858 | classification | 2,034 | - |
| `hia` | HIA_Hou | 4259591 | classification | 578 | yes |
| `pgp` | Pgp_Broccatelli | 4259597 | classification | 1,212 | yes |
| `bioavailability` | Bioavailability_Ma | 4259567 | classification | 640 | yes |
| `lipophilicity` | Lipophilicity_AstraZeneca | 4259595 | regression | 4,200 | yes |
| `solubility` | Solubility_AqSolDB | 4259610 | regression | 9,982 | yes |
| `bbb` | BBB_Martins | 4259566 | classification | 1,965 | yes |
| `ppbr` | PPBR_AZ | 6413140 | regression | 1,614 | yes |
| `vdss` | VDss_Lombardo | 4267387 | regression | 1,111 | yes |
| `cyp2c9_veith` | CYP2C9_Veith | 4259577 | classification | 12,092 | yes |
| `cyp2d6_veith` | CYP2D6_Veith | 4259580 | classification | 13,130 | yes |
| `cyp3a4_veith` | CYP3A4_Veith | 4259582 | classification | 12,328 | yes |
| `cyp1a2_veith` | CYP1A2_Veith | 4259573 | classification | 12,579 | - |
| `cyp2c19_veith` | CYP2C19_Veith | 4259576 | classification | 12,665 | - |
| `cyp2c9_substrate` | CYP2C9_Substrate_CarbonMangels | 4259584 | classification | 666 | yes |
| `cyp2d6_substrate` | CYP2D6_Substrate_CarbonMangels | 4259578 | classification | 663 | yes |
| `cyp3a4_substrate` | CYP3A4_Substrate_CarbonMangels | 4259581 | classification | 667 | yes |
| `half_life` | Half_Life_Obach | 4266799 | regression | 665 | yes |
| `clearance_hepatocyte` | Clearance_Hepatocyte_AZ | 4266187 | regression | 1,020 | yes |
| `clearance_microsome` | Clearance_Microsome_AZ | 4266186 | regression | 1,102 | yes |
| `ld50` | LD50_Zhu | 4267146 | regression | 7,342 | yes |
| `herg` | hERG | 4259588 | classification | 645 | yes |
| `herg_karim` | hERG_Karim | 6822246 | classification | 13,445 | - |
| `ames` | AMES | 4259564 | classification | 7,255 | yes |
| `dili` | DILI | 4259585 | classification | 475 | yes |
| `carcinogens` | Carcinogens_Lagunin | 4259570 | classification | 276 | - |
| `skin_reaction` | Skin Reaction | 4259609 | classification | 404 | - |
| `tox21_nr_ar` | Tox21 (NR-AR) | 4259612 | classification | 7,265 | - |

Each is fetched from `https://dataverse.harvard.edu/api/access/datafile/<id>`.

## The published benchmark splits

`admetus benchmark run` needs the benchmark group's own train/test partition, not
one of ours, and that is published separately from the datasets: one archive,
`admet_group.zip`, Dataverse file id 4426004, 1.4 MB, holding `train_val.csv` and
`test.csv` for each of the 22 endpoints of the official group. `admetus benchmark
fetch` downloads and unpacks it.

Its SHA-256 is pinned in `src/admetus/data/benchmark.py`, on the same terms as the
datasets: the publisher provides no checksum, so this is trust on first use with
the decision frozen in version control. The seven endpoints outside the official
group have no published split, and asking for one is refused rather than
approximated.

The archive's directory names are the dataset names lowercased, which is the
registry's `tdc_name` folded down; the mapping is asserted for all 22 in
`tests/unit/test_data_benchmark.py` rather than assumed.

## Normalization applied

| Endpoint | What differs from the raw file |
|---|---|
| `ppbr` | The published file covers several species; only *Homo sapiens* rows are used |
| `tox21_nr_ar` | The file is wide, one column per assay; the NR-AR column is selected and rows without that label dropped |
| `solubility` | Salts are kept rather than reduced to their largest fragment, because the measured solubility belongs to the salt |
| all | Duplicate structures are collapsed. Regression takes the group median; a classification group whose labels disagree is dropped, since a contradictory label teaches nothing |

The exact counts before and after are recorded in each model's `bundle.json`
under `provenance.dataset`, so what a model was trained on can be reconstructed.

## Notes on specific datasets

- **`herg` and `herg_karim`** are different curations of the same assay, with
  substantial compound overlap and different label definitions. Treating their
  two predictions as independent evidence would be wrong.
- **The five CYP inhibition panels** (`cyp1a2_veith`, `cyp2c9_veith`,
  `cyp2c19_veith`, `cyp2d6_veith`, `cyp3a4_veith`) derive from the same screening
  library, so their compound sets, errors and domain flags are correlated.
- **`tox21_nr_ar`** is the androgen receptor assay alone, not general toxicity.
  The other eleven assays in that file can be added as further registry entries
  without code changes.
- **`ld50`** contains inorganics, metals and mixtures that RDKit cannot
  featurize. Those rows are reported and excluded, never substituted.


# OpenADMET data-catalogs

A second source, served by `admetus openadmet`. Its models are trained by the same
pipeline over the same feature space, and kept entirely apart: a separate registry, a
separate models directory, separate manifests, and endpoint keys disjoint from the 29
above. A bundle records which source it came from and is refused in the other's
directory.

Nothing is redistributed here either. `admetus openadmet data fetch` downloads each
deposition at use time from the project's own repository.

## Where it comes from, and how it is pinned

[OpenADMET/data-catalogs](https://github.com/OpenADMET/data-catalogs), tag **v0.3.0**,
commit `c95aff3aa35e0adfb2f684889b495d39948fdf71`. The parquet files are committed
blobs rather than LFS pointers, so a commit-pinned
`raw.githubusercontent.com` URL is immutable, and the SHA-256 recorded for each file
is a second, independent check on the same bytes. That is a stronger guarantee than
the Dataverse path above, where the publisher provides no checksum at all and the pin
is trust on first use.

The catalogs also name `s3://openadmet-data-public-dev` objects, which are not
version-controlled. Those are not used: the git copies are the pinnable ones, and
reading them needs no `intake`, no `s3fs` and no AWS credentials.

The repository is Apache-2.0. The data in it is derived from **ChEMBL** and
**PubChem**, whose own terms and primary references apply; check them on the source's
own pages rather than relying on this summary.

## What is registered here

46 endpoints, 152,978 labelled rows, every one an `*_aggregated.parquet` deposition
of the ChEMBL 37 or PubChem snapshot.

| Family | Endpoints | Rows | Label column | Unit |
|---|---|---|---|---|
| LogD | 1 | 26,425 | `standard_value_mean` | logD |
| Caco-2 permeability | 3 | 11,072 | `LogPapp`, `standard_value_mean` | log10(cm/s), 10^-6 cm/s |
| MDCK permeability | 3 | 4,064 | `standard_value_mean` | 10^-6 cm/s |
| Plasma protein binding | 2 | 6,718 | `LogUnbound` | log10(percent unbound) |
| pChEMBL, mixed assay types | 11 | 65,169 | `pchembl_value_mean` | pChEMBL |
| pIC50 | 13 | 26,112 | `pchembl_value_mean` | pIC50 |
| pKi | 5 | 2,157 | `pchembl_value_mean` | pKi |
| pEC50 | 6 | 4,908 | `pchembl_value_mean` | pEC50 |
| Tox21 | 2 | 6,353 | `OPENADMET_LOGAC50` | pAC50 |

The registry is generated, not typed: `scripts/openadmet_inventory.py` reads every
deposition and records its digest, row count and column ranges, and
`scripts/openadmet_registry.py` turns that report into
`src/admetus/data/openadmet.yaml`. 46 entries each carrying a digest cannot be
hand-copied correctly, and a registry with one wrong digest refuses a dataset for a
reason nobody can find.

## What the files actually contain, which is not what the guidelines say

The repository publishes
`openadmet_activity_data_deposition_guidelines.pdf`, which requires every aggregated
file to carry `OPENADMET_TARGET`, `OPENADMET_TARGET_ID`, `OPENADMET_ENDPOINT`,
`OPENADMET_UNITS`, `OPENADMET_SOURCE`, `OPENADMET_SOURCE_VERSION` and `n_records`.

**69 of the 78 files carry none of them.** Nine carry only `n_records`. What they do
carry is `OPENADMET_CANONICAL_SMILES`, `OPENADMET_INCHIKEY` and the `assay_id_count`
the guidelines say to replace. The two Tox21 files name their identifier `INCHIKEY`
instead.

So the `target`, `endpoint_type` and `unit` in the registry are **declared from the
deposition path, not verified against the file**. There is nothing in the data to
check them against. The registry says so in its own header rather than implying a
check it does not make.

The per-collection `README.md` the guidelines require, recording units, the
aggregation rule, the trimming bounds and the licence, does not exist for
`ChEMBL_LogD`, `CHEMBL_CACO2` or `ChEMBL_Microsomal`. The files are the only source of
truth, which is why reading them came first.

## Normalization applied to the depositions

| Endpoint | What differs from the deposition |
|---|---|
| `logd`, `caco2_papp_ab`, `caco2_papp_ba`, `ppb_human`, `ppb_mouse` | The `trimmed/` deposition is used, not the base one |
| all | `standard_value_median` is never read; see below |
| all | Rows with no value in the selected column are dropped and counted. The depositions are sparse |

**`trimmed/` trims one column, not the file.** In `ChEMBL37_LogD` the base
`standard_value_mean` spans -13.29 to 4486, which is not a logD. In the `trimmed/`
copy that column spans -4 to 8 -- but `standard_value_median` in the same trimmed file
still spans -13.29 to 4486. Reading the median column from a trimmed deposition
silently undoes the trimming, so the median columns are not used at all.

The trimmed Caco-2 and PPB depositions are also the only ones carrying the derived log
columns `LogPapp` and `LogUnbound`, which are the model-ready values.

## What was measured and left out

Recorded rather than omitted silently: "we looked and decided not to" and "we never
looked" are different, and only one of them is honest.

- **The microsomal depositions (HLM, MLM, RLM; 6 files).** Both the `scaled` and
  `unscaled` variants carry negative clearances and span five to six orders of
  magnitude against a median near 30-125 -- HLM scaled runs -66.6 to 2,691,000. There
  is no trimmed variant, no derived log column, and no collection README defining what
  `scaled` means. Clipping or log-transforming them here would invent a preprocessing
  step the publisher does not publish.
- **Seven depositions below the row floor**, with their measured counts:
  `ChEMBL_Ki_PXR` (2), `ChEMBL_Ki_CYP2J2` (4), `ChEMBL_Ki_AHR` (8),
  `ChEMBL_IC50_CYP2J2` (48), `ChEMBL_permissive_CYP2J2` (48), `ChEMBL_Ki_CYP1A2` (50),
  `ChEMBL_IC50_CAR` (65). The training portion is 80% of the rows and `cv_folds`
  refuses below three folds of 20 validation rows each, so 75 labelled rows is the
  smallest dataset that can be scored at all.
- **The `ChEMBL_IC50_CYP_` and `ChEMBL_IC50_CYP_TDI_` slices (14 files).** The first
  duplicates the top-level IC50 deposition for the same target to within a few dozen
  rows; the second is time-dependent inhibition, 2 to 191 rows per target.
- **`*_raw.parquet`**, which is one row per measurement with document provenance
  rather than one row per compound.
- **The ChEMBL 35 depositions**, superseded by ChEMBL 37 in the same collections.
- **BindingDB, EveBio and `ChEMBL_GPCR_aminergic`** (about 130 aggregated files, 107
  of them aminergic GPCRs). These are potency against arbitrary targets rather than
  ADMET properties, and including them would change what this tool is.
- **`catalogs/structures/`**, which holds protein structures rather than a
  SMILES-to-label table.

## The PXR challenge split

One OpenADMET endpoint has a published train/test partition and a public leaderboard:
the PXR blind challenge, at
[openadmet/pxr-challenge-train-test](https://huggingface.co/datasets/openadmet/pxr-challenge-train-test),
CC-BY-4.0. `admetus openadmet benchmark` trains on its 4,139-row training split and
scores its 513-compound test set, which is the protocol the leaderboard's entrants
followed. Every other endpoint is reported on the random held-out set, because
inventing a partition and printing the score beside a leaderboard would have it read
as comparable when it is not.

The files are pinned to dataset revision `063e723841063c2dfa86231f58fb59a6a738d113`
rather than to `main`: the dataset's own changelog records a SMILES correction, so a
copy taken from the branch before that date is a different dataset under the same
name. The test labels live in `pxr-challenge_TEST_PHASE_1_UNBLINDED.csv` (253
compounds) and `pxr-challenge_TEST_PHASE_2_UNBLINDED.csv` (260); the `TEST_BLINDED`
file is the same compounds with the labels removed.

**Leakage was measured, not assumed.** A model trained on a ChEMBL PXR deposition and
scored on those 513 compounds is only scored on held-out rows if none of them is in
its training data, and both come from public sources.
`scripts/openadmet_pxr_overlap.py` compares standardized InChIKeys -- the structures
as the pipeline sees them, since the same molecule is written differently by different
curators -- and found **zero** overlap for all four PXR depositions
(`pxr_permissive` 952 rows, `pxr_ic50` 206, `pxr_ec50` 655, `pxr_tox21` 3,333). The
script refuses to report "clean" unless the depositions are shown to overlap *each
other*, which they do heavily by construction, because a comparison that is broken and
a comparison that finds nothing look identical from the outside.

## Citing the leaderboard values

The README compares this project's official-protocol numbers with the TDC
leaderboard's published entries. Those entries are third-party submissions listed at
<https://tdcommons.ai/benchmark/admet_group/overview/>, each with its own contact and
paper; they are cited, not measured here, and the pages carry no date for them. Read
them from the source rather than from this repository if anything depends on them.

The OpenADMET PXR leaderboard is cited the same way, from
<https://doi.org/10.5281/zenodo.21786098>.
