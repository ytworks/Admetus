"""Read the OpenADMET data-catalogs depositions and report what is actually in them.

Nothing in `openadmet.yaml` may be guessed. This script is where every value in it
comes from: the SHA-256, the row count, the label column's real name, the range that
column actually spans. It writes a JSON report; the registry is filled from that
report, and the commit that fills it names the run that produced it.

It exists because the upstream documentation does not describe these files. Two
findings from the first survey, both of which would have become silent bugs:

* **The deposition guidelines are aspirational.** They require every aggregated file
  to carry `OPENADMET_TARGET`, `OPENADMET_ENDPOINT`, `OPENADMET_UNITS`,
  `OPENADMET_SOURCE`, `OPENADMET_SOURCE_VERSION` and `n_records`. The ChEMBL
  depositions carry none of them -- only `OPENADMET_CANONICAL_SMILES` and
  `OPENADMET_INCHIKEY`, plus the `assay_id_count` the guidelines say to replace. So
  the target, the endpoint and the unit cannot be verified against the file; they
  have to be read off the path and declared, and the registry has to say that they
  are undermined rather than checked.
* **`trimmed/` trims one column, not the file.** In `ChEMBL37_LogD`, the base
  `standard_value_mean` spans -13.29 to 4486, which is not LogD. In the `trimmed/`
  copy of the same file, `standard_value_mean` spans -4 to 8 -- but
  `standard_value_median` in that same trimmed file still spans -13.29 to 4486. A
  reader who takes the median column from a trimmed file gets untrimmed values.

So every column of every candidate file is reported with its range, and base and
variant depositions are reported side by side. The ranges are the evidence; the
registry entries are the conclusion.

Usage::

    python scripts/openadmet_inventory.py --out docs/openadmet-inventory.json
    python scripts/openadmet_inventory.py --collection ChEMBL_LogD --out /tmp/logd.json

Network and pyarrow are required; CI runs neither.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

#: The deposition this inventory describes. A tag, not a branch: the parquet files
#: are committed blobs, so a commit-pinned raw URL is immutable, and the digest this
#: script records is a second, independent check on the same bytes.
REPOSITORY = "OpenADMET/data-catalogs"
COMMIT = "c95aff3aa35e0adfb2f684889b495d39948fdf71"
TAG = "v0.3.0"

CLONE_URL = f"https://github.com/{REPOSITORY}.git"
RAW_BASE = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}"

#: Collections in scope: measured ADMET properties, and the ADME-relevant targets
#: (metabolising enzymes, the hERG channel, the nuclear receptors that regulate
#: them). BindingDB, EveBio and ChEMBL_GPCR_aminergic are potency against arbitrary
#: targets rather than ADMET; catalogs/structures holds protein structures rather
#: than a SMILES-to-label table. Neither is in scope.
COLLECTIONS = (
    "ChEMBL_LogD",
    "CHEMBL_CACO2",
    "CHEMBL_MDCK",
    "ChEMBL_Microsomal",
    "ChEMBL_PPB",
    "ChEMBL_pChEMBL_permissive",
    "ChEMBL_pChEMBL_IC50",
    "ChEMBL_pChEMBL_Ki",
    "ChEMBL_pChEMBL_EC50",
    "pubchem_tox21",
)

#: Only the model-ready product. `_raw` is one row per measurement with document
#: provenance; `_aggregated` is one row per compound, the shape every dataset in this
#: project has. `pubchem_tox21` predates the naming convention and is matched by its
#: own prefix.
AGGREGATED_SUFFIX = "_aggregated.parquet"
TOX21_PREFIX = "catalogs/activities/pubchem_tox21/final/cleaned_"

#: Depositions of this source version. Entry names are stable across versions by
#: design, so taking the newer one is a swap rather than a re-derivation.
SOURCE_VERSION = "ChEMBL37"

#: Columns that could be the structure or the identifier. The ChEMBL collections and
#: the tox21 collection disagree about the identifier's name, so both are looked for
#: rather than assumed.
SMILES_CANDIDATES = ("OPENADMET_CANONICAL_SMILES",)
ID_CANDIDATES = ("OPENADMET_INCHIKEY", "INCHIKEY")

#: Identity columns the deposition guidelines require. Reported as *missing* rather
#: than assumed present, because in practice they are missing.
GUIDELINE_IDENTITY_COLUMNS = (
    "OPENADMET_TARGET",
    "OPENADMET_TARGET_ID",
    "OPENADMET_ENDPOINT",
    "OPENADMET_UNITS",
    "OPENADMET_SOURCE",
    "OPENADMET_SOURCE_VERSION",
    "n_records",
)

#: A string column with more distinct values than this is data, not an attribute, so
#: its values are counted instead of listed.
MAX_DISTINCT_REPORTED = 8

USER_AGENT = "admetus/openadmet-inventory"
TIMEOUT = 300.0


def clone_tree(cache: Path) -> Path:
    """A blobless clone of the catalogs repository, for the file listing alone.

    The GitHub contents and tree APIs are rate limited for unauthenticated callers
    and return 403 part way through a walk, which yields a listing that looks
    complete and is not. `--filter=blob:none` fetches the commits and trees without
    the parquet blobs, so the listing is complete and costs almost nothing. The
    blobs themselves come from the raw CDN, pinned to the same commit.
    """
    repo = cache / "data-catalogs"
    if not (repo / ".git").is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", "--quiet", CLONE_URL, str(repo)],
            check=True,
        )
    # `--long` is deliberately not passed: it asks for blob sizes, which a blobless
    # clone has to fetch one at a time, turning a listing into hundreds of requests.
    listing = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", COMMIT, "--", "catalogs/activities"],
        check=True, capture_output=True, text=True,
    )
    (cache / "paths.txt").write_text(listing.stdout, encoding="utf-8")
    return cache / "paths.txt"


def candidate_paths(listing: Path, collections: tuple[str, ...]) -> list[str]:
    """Aggregated parquet paths for this source version, in listing order."""
    paths: list[str] = []
    for line in listing.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        parts = line.split("/")
        if len(parts) < 3 or parts[2] not in collections:
            continue
        if line.startswith(TOX21_PREFIX) and line.endswith(".parquet"):
            paths.append(line)
            continue
        if not line.endswith(AGGREGATED_SUFFIX):
            continue
        # The deposition directory is the fourth component, e.g. ChEMBL37_LogD.
        if len(parts) >= 4 and parts[3].startswith(SOURCE_VERSION):
            paths.append(line)
    return paths


def fetch(url: str) -> bytes:
    """Fetch a URL, returning its bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310 - pinned https above
        return response.read()


def _column_summary(values: list[Any]) -> dict[str, Any]:
    """Describe one column from its non-null values."""
    present = [v for v in values if v is not None]
    summary: dict[str, Any] = {"n_present": len(present), "n_null": len(values) - len(present)}
    if not present:
        summary["all_null"] = True
        return summary
    if isinstance(present[0], str):
        distinct = sorted(set(present))
        summary["kind"] = "string"
        summary["n_distinct"] = len(distinct)
        if len(distinct) <= MAX_DISTINCT_REPORTED:
            summary["values"] = distinct
        return summary
    ordered = sorted(present)
    summary["kind"] = "numeric"
    summary["min"] = ordered[0]
    summary["p50"] = ordered[len(ordered) // 2]
    summary["max"] = ordered[-1]
    return summary


def describe(path: str, raw: bytes) -> dict[str, Any]:
    """Everything the registry needs from one parquet file, read from the file.

    No column is assumed to exist. What the file turns out to have is the report.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(io.BytesIO(raw))
    names = list(table.column_names)
    columns = {name: _column_summary(table.column(name).to_pylist()) for name in names}

    smiles_column = next((c for c in SMILES_CANDIDATES if c in names), None)
    id_column = next((c for c in ID_CANDIDATES if c in names), None)

    # A label candidate is a numeric column that is not an identifier, not a count,
    # not a dispersion and not entirely null. The choice between the survivors is a
    # judgement made from the ranges below, and recorded in the registry.
    label_candidates = [
        name for name, summary in columns.items()
        if summary.get("kind") == "numeric"
        and not summary.get("all_null")
        and not name.endswith(("_std", "_count"))
        and name not in ("OPENADMET_COUNTERSCREEN_VIABLE",)
    ]

    return {
        "path": path,
        "url": f"{RAW_BASE}/{path}",
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "n_rows": table.num_rows,
        "columns": columns,
        "smiles_column": smiles_column,
        "id_column": id_column,
        "label_candidates": label_candidates,
        "missing_guideline_columns": [c for c in GUIDELINE_IDENTITY_COLUMNS if c not in names],
        "variant": _variant_of(path),
    }


def _variant_of(path: str) -> str:
    """Which flavour of a deposition this file is, from its path."""
    for marker in ("trimmed", "scaled", "unscaled"):
        if f"/{marker}/" in path or f"_{marker}_" in path:
            return marker
    return "base"


def trainable(n_rows: int) -> dict[str, Any]:
    """Whether a row count can be trained, by this project's own thresholds.

    Not a rule of thumb: `splits.cv_folds` refuses below `3 * MIN_FOLD_ROWS`
    training rows, and the training portion is 80% of the rows, so 75 usable rows is
    the smallest dataset that yields three scorable folds. `low_confidence` is the
    flag the bundle carries when the test set is too small to read as a point
    estimate.
    """
    from admetus.data.registry import LOW_CONFIDENCE_ROWS
    from admetus.data.splits import DEFAULT_TEST_FRACTION, MIN_FOLD_ROWS

    n_train = int(n_rows * (1 - DEFAULT_TEST_FRACTION))
    return {
        "n_train_estimate": n_train,
        "can_fold": n_train >= 3 * MIN_FOLD_ROWS,
        "low_confidence": n_rows < LOW_CONFIDENCE_ROWS,
    }


def usable_rows(record: dict[str, Any], label: str) -> int:
    """How many rows carry both a structure and a value in the named column.

    The row count of the file is not the row count of the dataset: a label column can
    be null on most rows, and that is what decides whether an endpoint can be trained.
    """
    summary = record["columns"].get(label)
    return 0 if summary is None else int(summary.get("n_present", 0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Write the JSON report here.")
    parser.add_argument(
        "--collection", action="append", default=None,
        help="Only this collection. Repeatable. Defaults to every collection in scope.",
    )
    parser.add_argument(
        "--cache", type=Path, default=Path(".openadmet-cache"),
        help="Where the blobless clone and the path listing are kept.",
    )
    args = parser.parse_args()

    collections = tuple(args.collection) if args.collection else COLLECTIONS
    unknown = [c for c in collections if c not in COLLECTIONS]
    if unknown:
        parser.error(f"not a collection in scope: {unknown}. Known: {list(COLLECTIONS)}")

    print(f"listing {REPOSITORY} at {TAG} ({COMMIT[:12]})", file=sys.stderr)
    paths = candidate_paths(clone_tree(args.cache), collections)
    print(f"{len(paths)} candidate file(s)\n", file=sys.stderr)

    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for path in paths:
        try:
            record = describe(path, fetch(f"{RAW_BASE}/{path}"))
        except Exception as exc:  # noqa: BLE001 - one bad file must not lose the rest
            failures.append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            continue
        record["collection"] = path.split("/")[2]
        record["trainable_by_file_rows"] = trainable(record["n_rows"])
        record["usable_rows_by_label"] = {
            label: usable_rows(record, label) for label in record["label_candidates"]
        }
        records.append(record)
        best = max(record["usable_rows_by_label"].values(), default=0)
        flag = "" if trainable(best)["can_fold"] else "   [too few labelled rows to fold]"
        print(
            f"{record['n_rows']:>7,} rows, {best:>7,} labelled  "
            f"{record['variant']:<8} {path.split('/')[-1]}{flag}",
            file=sys.stderr,
        )

    report = {
        "repository": REPOSITORY,
        "commit": COMMIT,
        "tag": TAG,
        "source_version": SOURCE_VERSION,
        "collections": list(collections),
        "n_files": len(records),
        "files": records,
        "failures": failures,
    }

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"\nwrote {args.out}", file=sys.stderr)
    else:
        print(text)

    print(
        f"\n{len(records)} file(s) described, {len(failures)} failure(s). "
        "Every value in openadmet.yaml comes from this report.",
        file=sys.stderr,
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
