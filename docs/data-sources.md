# Data sources

Every model in Admetus is trained on a publicly published dataset. Nothing here is
redistributed: `admetus data fetch` downloads each file at use time from Harvard
Dataverse, where Therapeutics Data Commons publishes them.

## Licensing

Each dataset is licensed by its publisher. Therapeutics Data Commons records them
as CC BY 4.0.

Per-dataset primary references are listed on each dataset's page at
<https://tdcommons.ai>.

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

Row counts come from the registry after filtering by species or assay and
excluding incomplete rows. Counts include duplicate structures and precede
featurization. The registry test checks this table against the packaged data.

| Endpoint | Dataset | Dataverse id | Task | Rows | Official group |
|---|---|---|---|---|---|
| `caco2` | Caco2_Wang | 4259569 | regression | 910 | yes |
| `pampa` | PAMPA_NCATS | 6695858 | classification | 2,035 | - |
| `hia` | HIA_Hou | 4259591 | classification | 578 | yes |
| `pgp` | Pgp_Broccatelli | 4259597 | classification | 1,219 | yes |
| `bioavailability` | Bioavailability_Ma | 4259567 | classification | 640 | yes |
| `lipophilicity` | Lipophilicity_AstraZeneca | 4259595 | regression | 4,200 | yes |
| `solubility` | Solubility_AqSolDB | 4259610 | regression | 9,982 | yes |
| `bbb` | BBB_Martins | 4259566 | classification | 2,039 | yes |
| `ppbr` | PPBR_AZ | 6413140 | regression | 1,614 | yes |
| `vdss` | VDss_Lombardo | 4267387 | regression | 1,130 | yes |
| `cyp2c9_veith` | CYP2C9_Veith | 4259577 | classification | 12,092 | yes |
| `cyp2d6_veith` | CYP2D6_Veith | 4259580 | classification | 13,130 | yes |
| `cyp3a4_veith` | CYP3A4_Veith | 4259582 | classification | 12,328 | yes |
| `cyp1a2_veith` | CYP1A2_Veith | 4259573 | classification | 12,579 | - |
| `cyp2c19_veith` | CYP2C19_Veith | 4259576 | classification | 12,665 | - |
| `cyp2c9_substrate` | CYP2C9_Substrate_CarbonMangels | 4259584 | classification | 669 | yes |
| `cyp2d6_substrate` | CYP2D6_Substrate_CarbonMangels | 4259578 | classification | 667 | yes |
| `cyp3a4_substrate` | CYP3A4_Substrate_CarbonMangels | 4259581 | classification | 670 | yes |
| `half_life` | Half_Life_Obach | 4266799 | regression | 667 | yes |
| `clearance_hepatocyte` | Clearance_Hepatocyte_AZ | 4266187 | regression | 1,213 | yes |
| `clearance_microsome` | Clearance_Microsome_AZ | 4266186 | regression | 1,102 | yes |
| `ld50` | LD50_Zhu | 4267146 | regression | 7,385 | yes |
| `herg` | hERG | 4259588 | classification | 655 | yes |
| `herg_karim` | hERG_Karim | 6822246 | classification | 13,445 | - |
| `ames` | AMES | 4259564 | classification | 7,278 | yes |
| `dili` | DILI | 4259585 | classification | 475 | yes |
| `carcinogens` | Carcinogens_Lagunin | 4259570 | classification | 280 | - |
| `skin_reaction` | Skin Reaction | 4259609 | classification | 404 | - |
| `tox21_nr_ar` | Tox21 | 4259612 | classification | 7,265 | - |

Each is fetched from `https://dataverse.harvard.edu/api/access/datafile/<id>`.

## The published benchmark splits

`admetus benchmark run` needs the benchmark group's own train/test partition, not
one of ours, and that is published separately from the datasets: one archive,
`admet_group.zip`, Dataverse file id 4426004, 1.4 MB, holding `train_val.csv` and
`test.csv` for each of the 22 endpoints of the official group. `admetus benchmark
fetch` downloads and unpacks it. Keep the ZIP beside the extracted files.
At load time, Admetus verifies the ZIP digest, then checks both CSV files
against the corresponding archive members before parsing them.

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
| all | Keep duplicate rows, including differing labels. Keep every fragment of salts and mixtures. |

These rules describe training on the individual datasets. Official evaluation
uses the published split files unchanged. In particular, the official `ppbr`
split has no species column and contains measurements from several species.
The human-only filter applies to the individual dataset.

The exact counts before and after are recorded in each model's `bundle.json`
under `provenance.dataset`, so what a model was trained on can be reconstructed.

## Notes on specific datasets

- **`herg` and `herg_karim`** are different curations of the same assay, with
  substantial compound overlap and different label definitions. Treating their
  two predictions as independent evidence would be wrong.
- **The five CYP inhibition panels** (`cyp1a2_veith`, `cyp2c9_veith`,
  `cyp2c19_veith`, `cyp2d6_veith`, `cyp3a4_veith`) derive from the same screening
  library, so their compound sets overlap and their errors can be correlated.
- **`tox21_nr_ar`** is the androgen receptor assay alone, not general toxicity.
  The other eleven assays in that file can be added as further registry entries
  without code changes.
- **`ld50`** contains inorganics, metals and mixtures that RDKit cannot
  featurize. Those rows are reported and excluded, never substituted.

