"""Count how many PXR challenge test compounds appear in the ChEMBL PXR depositions.

The PXR blind challenge is the one OpenADMET endpoint with a public leaderboard a
third party can score against, which makes it the one place a number here can be
compared with someone else's. That only holds if the model has not seen the test
compounds.

Two trainings are possible and they do not mean the same thing:

1. Train on what the entrants had -- the published training split plus Analog Set 1,
   which was released to them at the end of phase 1 -- and score Analog Set 2, which
   the organisers state the final standings are evaluated strictly on. This is the
   only number that may be put beside theirs.
2. Train on a ChEMBL PXR deposition, score the same compounds. That measures the
   ChEMBL curation, not the challenge protocol -- and both come from public sources,
   so the scored compounds may well be in the training data.

This script measures the overlap for (2), by standardized InChIKey, before any such
number is quoted. It also reports the challenge's own training side against the
scored set, which is the control: that overlap must be zero by construction. If
the overlap cannot be measured, the number is not published.
The project has been here once already: grouping scaffolds by input string rather
than standardized structure put 9 of 129 held-out hERG molecules into a training
scaffold and cost two retrains.

Structures are compared the way the pipeline sees them: the registry's own
standardization, then RDKit's InChIKey. Comparing the published SMILES strings
instead would under-count, since the same molecule is written differently by
different curators.

Usage::

    python scripts/openadmet_pxr_overlap.py --test-dir <dir with the challenge CSVs>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

#: The set the published final standings are computed over: Analog Set 2, the 260
#: compounds unblinded when the challenge closed. Analog Set 1's 253 were released
#: at the end of phase 1, so entrants could train on them -- they belong on the
#: training side and are checked as such, not as part of the scored set.
SCORED_FILES = ("pxr-challenge_TEST_PHASE_2_UNBLINDED.csv",)
TRAIN_FILES = (
    "pxr-challenge_TRAIN.csv",
    "pxr-challenge_TEST_PHASE_1_UNBLINDED.csv",
)

SMILES_COLUMN = "SMILES"
LABEL_COLUMN = "pEC50"

#: Registered endpoints whose training data could contain a challenge test compound.
#: PXR appears in four ChEMBL slices and once in Tox21.
PXR_ENDPOINTS = ("pxr_permissive", "pxr_ic50", "pxr_ec50", "pxr_tox21")


def inchikeys(smiles: list[str]) -> tuple[set[str], int]:
    """Standardized InChIKeys for a list of SMILES, and how many could not be parsed.

    Standardization first, so that a salt, a charge state or a tautomer written one
    way by ChEMBL and another by the challenge does not read as two molecules.
    """
    from rdkit import Chem, RDLogger

    from admetus.chem.spec import get_spec
    from admetus.chem.standardize import standardize

    RDLogger.DisableLog("rdApp.*")
    pipeline = get_spec().standardize

    keys: set[str] = set()
    failed = 0
    for text in smiles:
        result = standardize(text, pipeline)
        if result.mol is None:
            failed += 1
            continue
        try:
            key = Chem.MolToInchiKey(result.mol)
        except Exception:  # noqa: BLE001 - a molecule that will not key is counted, not guessed at
            failed += 1
            continue
        if key:
            keys.add(key)
        else:
            failed += 1
    return keys, failed


def read_column(path: Path, column: str) -> list[str]:
    """One column of a CSV, as text."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"{path} has no rows")
    if column not in rows[0]:
        raise SystemExit(f"{path} has no {column!r} column; header is {list(rows[0])}")
    return [r[column] for r in rows if r.get(column)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True, help="Where the challenge CSVs are.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw-openadmet"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from admetus.data import loader
    from admetus.data.registry import OPENADMET, get_endpoint

    test_smiles: list[str] = []
    for name in SCORED_FILES:
        path = args.test_dir / name
        if not path.is_file():
            raise SystemExit(f"missing {path}. Fetch the challenge split first.")
        test_smiles += read_column(path, SMILES_COLUMN)

    train_smiles: list[str] = []
    for name in TRAIN_FILES:
        path = args.test_dir / name
        if not path.is_file():
            raise SystemExit(f"missing {path}. Fetch the challenge split first.")
        train_smiles += read_column(path, SMILES_COLUMN)

    test_keys, test_failed = inchikeys(test_smiles)
    challenge_train_keys, challenge_failed = inchikeys(train_smiles)

    print(f"challenge test:  {len(test_smiles)} rows, {len(test_keys)} distinct keys, "
          f"{test_failed} unparseable", file=sys.stderr)
    print(f"challenge train: {len(train_smiles)} rows, {len(challenge_train_keys)} distinct keys, "
          f"{challenge_failed} unparseable", file=sys.stderr)

    report: dict[str, Any] = {
        "test_rows": len(test_smiles),
        "test_distinct_inchikeys": len(test_keys),
        "test_unparseable": test_failed,
        "challenge_train": {
            "rows": len(train_smiles),
            "distinct_inchikeys": len(challenge_train_keys),
            "overlap_with_test": len(challenge_train_keys & test_keys),
        },
        "chembl_depositions": {},
    }
    deposition_keys: dict[str, set[str]] = {}

    # The challenge's own split is the control: whatever it shows is the standard the
    # leaderboard entrants were held to, and the ChEMBL figures are read against it.
    print(f"\n{'deposition':<18} {'rows':>7} {'keys':>7} {'overlap':>8}  share of scored",
          file=sys.stderr)
    print(f"{'challenge train':<18} {len(train_smiles):>7} {len(challenge_train_keys):>7} "
          f"{len(challenge_train_keys & test_keys):>8}  "
          f"{len(challenge_train_keys & test_keys) / max(len(test_keys), 1):>6.1%}", file=sys.stderr)

    for key in PXR_ENDPOINTS:
        endpoint = get_endpoint(key, OPENADMET)
        dataset = loader.load(endpoint, args.data_dir)
        keys, failed = inchikeys(dataset.smiles)
        deposition_keys[key] = keys
        overlap = keys & test_keys
        report["chembl_depositions"][key] = {
            "rows": len(dataset),
            "distinct_inchikeys": len(keys),
            "unparseable": failed,
            "overlap_with_test": len(overlap),
            "share_of_test": len(overlap) / max(len(test_keys), 1),
        }
        print(f"{key:<18} {len(dataset):>7} {len(keys):>7} {len(overlap):>8}  "
              f"{len(overlap) / max(len(test_keys), 1):>6.1%}", file=sys.stderr)

    # A comparison that finds nothing and a comparison that is broken look identical
    # from the outside, and "clean" is exactly the answer a broken one would give. The
    # depositions overlap each other heavily by construction -- `permissive` pools the
    # assay types the others hold separately -- so if the keys do not meet there, they
    # would not meet anywhere, and the verdict above means nothing.
    control = {}
    for i, left in enumerate(PXR_ENDPOINTS):
        for right in PXR_ENDPOINTS[i + 1:]:
            control[f"{left}|{right}"] = len(deposition_keys[left] & deposition_keys[right])
    report["self_check"] = {
        "pairwise_overlap_between_depositions": control,
        "meaningful": any(n > 0 for n in control.values()),
    }
    if not report["self_check"]["meaningful"]:
        raise SystemExit(
            "the depositions do not overlap each other either, so this comparison is not "
            "measuring anything. Do not read the verdict above as clean."
        )
    print(f"\nself-check: depositions overlap each other at "
          f"{sorted(control.values(), reverse=True)[0]} compounds, so the comparison works",
          file=sys.stderr)

    worst = max(
        (v["overlap_with_test"] for v in report["chembl_depositions"].values()), default=0
    )
    report["verdict"] = (
        "clean" if worst == 0 else
        f"{worst} of the {len(test_keys)} test compounds appear in at least one ChEMBL "
        "PXR deposition, so a model trained on one and scored on the challenge test set "
        "is not scored on held-out rows"
    )
    print(f"\n{report['verdict']}", file=sys.stderr)

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
