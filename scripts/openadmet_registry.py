"""Write `openadmet.yaml` from the inventory report, rather than typing it.

Sixty-odd entries, each carrying a SHA-256 and a measured row count, cannot be
hand-typed correctly, and a registry with one wrong digest refuses a dataset for a
reason nobody can find. So the same rule the accuracy tables follow applies here:
the numbers are generated from a measurement, and the file is regenerated rather
than edited.

What is *judgement* lives in this file, in `LABEL_RULES` and `SKIP`, where it can be
read and argued with. What is *measurement* lives in the inventory report. Nothing
crosses over: no range, digest or row count is written here.

The judgements, and why:

* **Caco-2 a->b / b->a and PPB take the `trimmed/` deposition.** Only the trimmed
  copies carry the derived log column (`LogPapp`, `LogUnbound`), and that column is
  the model-ready one. Caco-2's `LogPapp` is log10(cm/s), the same unit as TDC's
  `caco2`, which is what makes that pair comparable at all.
* **`standard_value_median` is never used.** In a trimmed deposition only
  `standard_value_mean` is trimmed; the median column still holds the untrimmed
  values. Reading the median from a trimmed file silently undoes the trimming.
* **The microsomal depositions are left out.** HLM, MLM and RLM, scaled and
  unscaled alike, carry negative clearances and span five to six orders of
  magnitude against a median near 30-125. There is no trimmed variant, no derived
  log column, and no collection README saying what `scaled` means. Clipping or
  log-transforming them here would be inventing a preprocessing step the publisher
  does not publish.
* **A deposition that cannot fill three folds is left out**, with its measured count
  recorded, rather than registered and left to fail at train time.

Usage::

    python scripts/openadmet_registry.py \\
        --inventory docs/openadmet-inventory.json \\
        --out src/admetus/data/openadmet.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, NamedTuple


#: The training portion is 80% of the rows and `splits.cv_folds` refuses below
#: `3 * MIN_FOLD_ROWS` of them, so this is the smallest dataset that yields three
#: scorable folds. Imported rather than repeated, so the two cannot drift.
def _row_floor() -> int:
    from admetus.data.splits import DEFAULT_TEST_FRACTION, MIN_FOLD_ROWS

    return int((3 * MIN_FOLD_ROWS) / (1 - DEFAULT_TEST_FRACTION) + 0.999)


class Rule(NamedTuple):
    """How one deposition becomes one endpoint."""

    key: str
    label: str
    unit: str
    target: str
    endpoint_type: str
    description: str


#: Keyed by the deposition's file name. A file not named here is not registered, and
#: `--strict` makes that an error rather than a silence, so a new deposition upstream
#: is noticed instead of dropped.
#:
#: Keys are disjoint from the 29 TDC keys on purpose: the two registries never share a
#: namespace, so a bundle directory, a tuning study and a prediction column cannot be
#: confused between sources even if someone points both at one directory.
LABEL_RULES: dict[str, Rule] = {
    # -- measured properties ------------------------------------------------
    "trimmed/ChEMBL_LogD_LogD_aggregated.parquet": Rule(
        "logd", "standard_value_mean", "logD", "LogD", "LogD",
        "Octanol/water distribution coefficient, ChEMBL curation, outliers trimmed upstream.",
    ),
    "trimmed/ChEMBL_Caco2_caco2_a_to_b_aggregated.parquet": Rule(
        "caco2_papp_ab", "LogPapp", "log10(cm/s)", "Caco2", "Papp",
        "Caco-2 apparent permeability, apical to basolateral.",
    ),
    "trimmed/ChEMBL_Caco2_caco2_b_to_a_aggregated.parquet": Rule(
        "caco2_papp_ba", "LogPapp", "log10(cm/s)", "Caco2", "Papp",
        "Caco-2 apparent permeability, basolateral to apical.",
    ),
    "ChEMBL_Caco2_caco2_all_caco_aggregated.parquet": Rule(
        "caco2_papp_all", "standard_value_mean", "10^-6 cm/s", "Caco2", "Papp",
        "Caco-2 apparent permeability, both directions pooled. Published on the linear scale.",
    ),
    "ChEMBL_MDCK_mdck_a_to_b_aggregated.parquet": Rule(
        "mdck_papp_ab", "standard_value_mean", "10^-6 cm/s", "MDCK", "Papp",
        "MDCK apparent permeability, apical to basolateral.",
    ),
    "ChEMBL_MDCK_mdck_b_to_a_aggregated.parquet": Rule(
        "mdck_papp_ba", "standard_value_mean", "10^-6 cm/s", "MDCK", "Papp",
        "MDCK apparent permeability, basolateral to apical.",
    ),
    "ChEMBL_MDCK_mdck_all_mdck_aggregated.parquet": Rule(
        "mdck_papp_all", "standard_value_mean", "10^-6 cm/s", "MDCK", "Papp",
        "MDCK apparent permeability, both directions pooled.",
    ),
    "trimmed/ChEMBL_PPB_HPPB_aggregated.parquet": Rule(
        "ppb_human", "LogUnbound", "log10(percent unbound)", "HPPB", "FractionUnbound",
        "Human plasma protein binding, as the log of the unbound percentage.",
    ),
    "trimmed/ChEMBL_PPB_MPPB_aggregated.parquet": Rule(
        "ppb_mouse", "LogUnbound", "log10(percent unbound)", "MPPB", "FractionUnbound",
        "Mouse plasma protein binding, as the log of the unbound percentage.",
    ),
    # -- PubChem Tox21 ------------------------------------------------------
    "cleaned_AHR_tox21_data.parquet": Rule(
        "ahr_tox21", "OPENADMET_LOGAC50", "pAC50", "AHR", "AC50",
        "Aryl hydrocarbon receptor activation, Tox21, as pAC50.",
    ),
    "cleaned_PXR_tox21_data.parquet": Rule(
        "pxr_tox21", "OPENADMET_LOGAC50", "pAC50", "PXR", "AC50",
        "Pregnane X receptor activation, Tox21, as pAC50.",
    ),
}

#: The pChEMBL collections are regular: one deposition per target per assay type, and
#: the label is always `pchembl_value_mean`, which is -log10(molar) and so already on a
#: log scale. Expanded into `LABEL_RULES` rather than special-cased downstream.
PCHEMBL_ASSAYS = {
    "permissive": ("ChEMBL_permissive_", "pChEMBL (mixed assay types)"),
    "ic50": ("ChEMBL_IC50_", "pIC50"),
    "ki": ("ChEMBL_Ki_", "pKi"),
    "ec50": ("ChEMBL_EC50_", "pEC50"),
}

#: Targets as the file names spell them, mapped to the key fragment and the display
#: name. The display names are written as they should appear, not case-folded at use:
#: "hERG" and "Pregnane X receptor" both lose their meaning under `.capitalize()`.
PCHEMBL_TARGETS = {
    "AHR": ("ahr", "Aryl hydrocarbon receptor"),
    "CAR": ("car", "Constitutive androstane receptor"),
    "CYP1A2": ("cyp1a2", "Cytochrome P450 1A2"),
    "CYP2B6": ("cyp2b6", "Cytochrome P450 2B6"),
    "CYP2C8": ("cyp2c8", "Cytochrome P450 2C8"),
    "CYP2C9": ("cyp2c9", "Cytochrome P450 2C9"),
    "CYP2C19": ("cyp2c19", "Cytochrome P450 2C19"),
    "CYP2D6": ("cyp2d6", "Cytochrome P450 2D6"),
    "CYP2J2": ("cyp2j2", "Cytochrome P450 2J2"),
    "CYP3A4": ("cyp3a4", "Cytochrome P450 3A4"),
    "FXR": ("fxr", "Farnesoid X receptor"),
    "HERG": ("herg", "hERG potassium channel"),
    "LXR_alpha": ("lxr_alpha", "Liver X receptor alpha"),
    "PXR": ("pxr", "Pregnane X receptor"),
    "VDR": ("vdr", "Vitamin D receptor"),
}

#: Depositions left out on purpose, with the reason. Recorded here rather than
#: omitted silently, because "we looked and decided not to" and "we never looked" are
#: different things and only one of them is honest.
SKIP: dict[str, str] = {
    "ChEMBL_Microsomal": (
        "HLM, MLM and RLM carry negative clearances and span five to six orders of "
        "magnitude against a median near 30-125, in both the scaled and unscaled "
        "depositions. There is no trimmed variant, no derived log column and no "
        "collection README defining 'scaled'. Clipping or log-transforming them here "
        "would invent a preprocessing step the publisher does not publish."
    ),
}

#: CYP_ and CYP_TDI_ are further slices of the IC50 collection. TDI (time-dependent
#: inhibition) holds 2 to 191 rows per target and is below the fold floor everywhere
#: but CYP3A4; the plain CYP_ slice duplicates the top-level IC50 deposition for the
#: same target within a few dozen rows. Neither earns a second endpoint per target.
PCHEMBL_IGNORED_PREFIXES = ("ChEMBL_IC50_CYP_",)


def build_pchembl_rules() -> dict[str, Rule]:
    """One rule per (assay type, target) deposition of the pChEMBL collections."""
    rules: dict[str, Rule] = {}
    for assay, (prefix, metric_name) in PCHEMBL_ASSAYS.items():
        for target, (fragment, label) in PCHEMBL_TARGETS.items():
            rules[f"{prefix}{target}_"] = Rule(
                key=f"{fragment}_{assay}",
                label="pchembl_value_mean",
                unit=metric_name,
                target=target,
                endpoint_type=assay.upper(),
                description=f"{label} activity from ChEMBL, as {metric_name}.",
            )
    return rules


#: Base depositions whose `trimmed/` copy is the one registered. Listed so they are
#: reported as superseded rather than as files no rule noticed -- the difference
#: between a decision and an oversight is the whole point of --strict.
SUPERSEDED_BY_TRIMMED = frozenset(
    name.split("/")[-1] for name in LABEL_RULES if name.startswith("trimmed/")
)


def rule_for(path: str) -> Rule | None:
    """The rule that governs this deposition, or None when it is not registered."""
    name = path.split("/")[-1]
    variant_name = "/".join(path.split("/")[-2:])

    if variant_name in LABEL_RULES:
        return LABEL_RULES[variant_name]
    if path.split("/")[-2] == "trimmed":
        # A trimmed file with no rule of its own is not the registered one.
        return None
    if name in LABEL_RULES:
        return LABEL_RULES[name]
    if any(name.startswith(p) for p in PCHEMBL_IGNORED_PREFIXES):
        return None

    for prefix, rule in build_pchembl_rules().items():
        if name.startswith(prefix):
            return rule
    return None


def ignore_reason(path: str) -> str | None:
    """Why this deposition is deliberately not registered, or None if nothing covers it."""
    name = path.split("/")[-1]
    if name in SUPERSEDED_BY_TRIMMED and path.split("/")[-2] != "trimmed":
        return "superseded by the trimmed deposition, which carries the derived log column"
    if name.startswith("ChEMBL_IC50_CYP_TDI_"):
        return "time-dependent-inhibition slice: 2 to 191 rows per target, below the fold floor"
    if name.startswith("ChEMBL_IC50_CYP_"):
        return "CYP slice of the IC50 collection: duplicates the top-level IC50 deposition"
    return None


def _yaml_quote(text: str) -> str:
    """Quote a scalar for YAML, conservatively."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render(report: dict[str, Any], selected: list[tuple[dict[str, Any], Rule]]) -> str:
    """The registry file, as text."""
    lines = [
        "# The OpenADMET endpoint registry: one entry per deposition Admetus trains on.",
        "#",
        "# GENERATED by scripts/openadmet_registry.py from docs/openadmet-inventory.json.",
        "# Do not edit by hand: every digest and row count here was measured by that run,",
        "# and the selection rules are in that script where they can be argued with.",
        "#",
        f"# Source: {report['repository']} at {report['tag']} ({report['commit']}).",
        "# The parquet files are committed blobs, so the commit pins the bytes and the",
        "# sha256 below is a second, independent check on the same bytes.",
        "#",
        "# target / endpoint_type / unit are DECLARED, NOT VERIFIED. The deposition",
        "# guidelines require every aggregated file to carry OPENADMET_TARGET,",
        "# OPENADMET_ENDPOINT and OPENADMET_UNITS, but 69 of the 78 files carry none of",
        "# them, so there is nothing in the data to check these against. They are read",
        "# off the deposition path. Saying otherwise would claim a guarantee we do not have.",
        "",
        "schema_version: 1",
        "source: openadmet",
        "",
        "repository:",
        f"  base_url: https://raw.githubusercontent.com/{report['repository']}",
        f"  commit: {report['commit']}",
        f"  tag: {report['tag']}",
        "",
        "datasets:",
    ]

    for record, rule in selected:
        lines += [
            f"  - name: {rule.key}",
            f"    path: {record['path']}",
            f"    filename: {rule.key}.parquet",
            "    fmt: parquet",
            f"    sha256: {record['sha256']}",
            f"    bytes: {record['bytes']}",
            f"    smiles_column: {record['smiles_column']}",
            f"    id_column: {record['id_column']}",
        ]

    lines += ["", "endpoints:"]
    for record, rule in selected:
        n_rows = record["usable_rows_by_label"][rule.label]
        lines += [
            f"  - key: {rule.key}",
            f"    dataset: {rule.key}",
            f"    label_name: {_yaml_quote(rule.label)}",
            "    task: regression",
            "    metric: mae",
            f"    unit: {_yaml_quote(rule.unit)}",
            f"    target: {_yaml_quote(rule.target)}",
            f"    endpoint_type: {_yaml_quote(rule.endpoint_type)}",
            "    in_official_group: false",
            f"    expected_rows: {n_rows}",
            f"    description: {_yaml_quote(rule.description)}",
        ]

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("docs/openadmet-inventory.json"))
    parser.add_argument("--out", type=Path, default=Path("src/admetus/data/openadmet.yaml"))
    parser.add_argument(
        "--strict", action="store_true",
        help="Fail when a deposition is neither registered nor explicitly skipped.",
    )
    args = parser.parse_args()

    report = json.loads(args.inventory.read_text(encoding="utf-8"))
    floor = _row_floor()

    selected: list[tuple[dict[str, Any], Rule]] = []
    too_small: list[tuple[str, int]] = []
    skipped: list[tuple[str, str]] = []
    ignored: list[tuple[str, str]] = []
    unclaimed: list[str] = []
    taken: dict[str, str] = {}

    for record in report["files"]:
        path = record["path"]
        collection = record["collection"]
        if collection in SKIP:
            skipped.append((path, SKIP[collection]))
            continue
        rule = rule_for(path)
        if rule is None:
            reason = ignore_reason(path)
            if reason:
                ignored.append((path, reason))
            else:
                unclaimed.append(path)
            continue
        n_rows = record["usable_rows_by_label"].get(rule.label, 0)
        if n_rows == 0:
            unclaimed.append(f"{path} (no column {rule.label!r})")
            continue
        if n_rows < floor:
            too_small.append((path, n_rows))
            continue
        if rule.key in taken:
            raise SystemExit(f"two depositions claim key {rule.key!r}: {taken[rule.key]} and {path}")
        taken[rule.key] = path
        selected.append((record, rule))

    # The one namespace rule the whole separation rests on.
    from admetus.data.registry import all_endpoints

    collision = sorted({e.key for e in all_endpoints()} & set(taken))
    if collision:
        raise SystemExit(f"these keys already exist in the TDC registry: {collision}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report, selected), encoding="utf-8")

    print(f"{len(selected)} endpoint(s) written to {args.out}")
    print(f"\nleft out, below the {floor}-row floor for three scorable folds: {len(too_small)}")
    for path, n in sorted(too_small, key=lambda t: t[1]):
        print(f"  {n:>6} rows  {path.split('/')[-1]}")
    print(f"\nleft out by an explicit rule: {len(skipped)}")
    for collection, reason in sorted({(p.split('/')[2], r) for p, r in skipped}):
        print(f"  {collection}: {reason.split('.')[0]}.")
    print(f"\nnot registered, on purpose: {len(ignored)}")
    for reason in sorted({r for _, r in ignored}):
        names = sorted(p.split("/")[-1] for p, r in ignored if r == reason)
        print(f"  {reason} ({len(names)}):")
        for name in names:
            print(f"    {name}")
    print(f"\nnot claimed by any rule: {len(unclaimed)}")
    for path in unclaimed:
        print(f"  {path.split('/')[-1]}")

    if args.strict and unclaimed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
