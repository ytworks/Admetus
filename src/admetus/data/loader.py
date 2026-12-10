"""Reading published dataset files into a normalized table.

The published files do not share a shape, so normalization is explicit and
asserted rather than assumed:

* most carry ``Drug_ID / Drug / Y``;
* some older ones carry ``ID / X / Y``;
* the plasma-protein-binding file adds a ``Species`` column and must be filtered
  to one species;
* the Tox21 file is wide, with one column per assay and a NaN for every compound
  that assay was not run on.

Row counts therefore differ from the raw files, and each endpoint records the
count it expects so an upstream revision is noticed instead of silently changing
what gets trained.

The OpenADMET depositions are parquet rather than TSV, and name their columns
``OPENADMET_CANONICAL_SMILES`` and ``OPENADMET_INCHIKEY``, so the file's shape is
declared by its registry entry rather than guessed from a list of spellings.

No pandas, either way. The TSV path is a few thousand rows that ``csv`` handles; the
parquet path uses ``pyarrow`` directly, imported inside the function so that the
inference install -- which never reads a dataset -- does not grow the dependency.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from admetus.data.registry import Endpoint, command_for
from admetus.errors import DependencyError, InputDataError
from admetus.logging import get_logger

log = get_logger("data.loader")

#: Accepted spellings of the identifier, structure and label columns.
ID_COLUMNS = ("Drug_ID", "ID")
SMILES_COLUMNS = ("Drug", "X", "SMILES")
LABEL_COLUMNS = ("Y",)

#: Raised past this share of unparseable labels: the file is not what we think.
MAX_BAD_LABEL_FRACTION = 0.01


@dataclass
class Dataset:
    """A normalized dataset ready to be featurized.

    Attributes:
        key: Endpoint key.
        ids: Compound identifiers, parallel to ``smiles``.
        smiles: Structures as published, before standardization.
        y: Labels, on the published scale.
        task: ``classification`` or ``regression``.
        provenance: What normalization did, for the bundle's record.
    """

    key: str
    ids: list[str]
    smiles: list[str]
    y: np.ndarray
    task: str
    provenance: dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.smiles)

    @property
    def n_positive(self) -> int:
        """Number of positive labels. Classification only."""
        return int(np.count_nonzero(self.y == 1))

    @property
    def pos_rate(self) -> float:
        """Share of positive labels, ``nan`` for regression or an empty set."""
        if self.task != "classification" or len(self) == 0:
            return float("nan")
        return self.n_positive / len(self)

    def summary(self) -> str:
        """One line for a log."""
        if self.task == "classification":
            return f"{self.key}: {len(self)} rows, {self.n_positive} positive ({self.pos_rate:.1%})"
        finite = self.y[np.isfinite(self.y)]
        if finite.size == 0:
            return f"{self.key}: {len(self)} rows, no finite labels"
        return (
            f"{self.key}: {len(self)} rows, y in [{finite.min():.4g}, {finite.max():.4g}], "
            f"median {float(np.median(finite)):.4g}"
        )


def _pick(header: list[str], candidates: tuple[str, ...], what: str, path: Path) -> int:
    """Return the index of the first candidate column present in the header."""
    for name in candidates:
        if name in header:
            return header.index(name)
    raise InputDataError(
        f"{path.name} has no {what} column. Looked for {list(candidates)}, header is {header}."
    )


def _read_rows(path: Path, fetch_command: str) -> tuple[list[str], list[list[str]]]:
    """Read a TSV file into a header and rows."""
    if not path.is_file():
        raise InputDataError(f"dataset file is missing: {path}. Run '{fetch_command}' first.")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        try:
            header = next(reader)
        except StopIteration:
            raise InputDataError(f"{path} is empty") from None
        rows = [row for row in reader if row]
    return header, rows


def _read_parquet(
    path: Path, fetch_command: str, wanted: tuple[str, ...]
) -> tuple[list[str], list[list[str]]]:
    """Read a parquet file into the same header-and-rows shape as the TSV path.

    Values are stringified so one normalization loop serves both formats. That buys
    a single code path for missing labels, short rows and the no-substitution rule,
    which is where the behaviour that matters lives, and it costs nothing in
    precision: ``str`` of a float is ``repr``, the shortest decimal that round-trips,
    so ``float(str(x)) == x`` for every finite double and the label comes back
    bit-for-bit.

    Only the columns the endpoint declares are read. The depositions carry up to a
    dozen columns an endpoint never looks at -- fit statistics, other assays' values
    -- and materialising them costs a Python string per cell for nothing. It also
    means a duplicate or unreadable column elsewhere in the file cannot take down an
    endpoint that does not use it.
    """
    if not path.is_file():
        raise InputDataError(f"dataset file is missing: {path}. Run '{fetch_command}' first.")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised by a monkeypatched import
        raise DependencyError(
            "reading a parquet dataset needs pyarrow, which is not installed. "
            "Install the training extra: pip install 'admetus[train]'"
        ) from exc

    available = set(pq.read_schema(path).names)
    missing = [name for name in wanted if name not in available]
    if missing:
        raise InputDataError(
            f"{path.name} has no column(s) {missing}, which its registry entry names. "
            f"Columns present: {sorted(available)}"
        )
    header = list(dict.fromkeys(wanted))
    table = pq.read_table(path, columns=header)
    try:
        columns = [table.column(name).to_pylist() for name in header]
    except Exception as exc:  # noqa: BLE001 - an ambiguous or unreadable column
        raise InputDataError(f"{path.name}: a declared column could not be read: {exc}") from exc
    rows = [[_as_text(value) for value in row] for row in zip(*columns)]
    return header, rows


def _as_text(value: object) -> str:
    """One parquet cell as the text the shared normalization loop expects.

    Booleans are written as 0/1 rather than ``str(True)``: ``float("True")`` raises,
    so a boolean label column would have every row counted as a missing label until
    `_check_labels` raised "no usable rows after normalization" -- a message blaming
    the data for a reader that could not read it. No registered endpoint has one
    today; the first classification deposition would have found this.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _declared_columns(endpoint: Endpoint) -> tuple[str, ...]:
    """The columns an endpoint's registry entry names, in header order.

    A parquet endpoint must declare all of them: there is no candidate-list fallback
    on this path, because the fallback for the identifier is the row index, and a
    positional identifier makes `fold_signature` -- and so every tuning study name --
    depend on how the file happens to be sorted.
    """
    datafile = endpoint.datafile
    names = [
        (datafile.smiles_column if datafile else None),
        (datafile.id_column if datafile else None),
        endpoint.label_name,
    ]
    if endpoint.species_filter:
        names.append("Species")
    return tuple(n for n in names if n)


def _declared_or_pick(
    header: list[str], declared: str | None, candidates: tuple[str, ...], what: str, path: Path
) -> int:
    """The declared column's index, or the first candidate's when none is declared."""
    if declared is None:
        return _pick(header, candidates, what, path)
    if declared not in header:
        raise InputDataError(
            f"{path.name} has no {what} column {declared!r}, which its registry entry "
            f"declares. Header is {header}."
        )
    return header.index(declared)


def _parse_label(text: str, task: str) -> float:
    """Parse one label cell, returning ``nan`` when it is absent or unreadable."""
    stripped = text.strip().strip('"')
    if not stripped or stripped.lower() in ("na", "nan", "none", "null"):
        return float("nan")
    try:
        value = float(stripped)
    except ValueError:
        return float("nan")
    if task == "classification" and value not in (0.0, 1.0):
        return float("nan")
    return value


def load(endpoint: Endpoint, directory: Path, verify_digest: bool = True) -> Dataset:
    """Read and normalize one endpoint's dataset.

    The file's digest is checked against the one pinned in the registry before any
    of it is read. The fetcher checks too, but a dataset can be altered after it
    was fetched, and a model's recorded provenance is only worth something if the
    bytes are verified at the point they are actually used.

    Args:
        endpoint: Which dataset to read.
        directory: Where ``admetus data fetch`` put the files.
        verify_digest: Check the file against the registry's pinned digest.
            Endpoints with no pin are read either way.

    Returns:
        A normalized :class:`Dataset`.

    Raises:
        InputDataError: The file is missing, does not match its pinned digest,
            has no recognizable columns, or is not the shape the endpoint
            describes.
    """
    path = Path(directory) / endpoint.dataset_filename
    fetch_command = f"{command_for(endpoint.source)} data fetch"
    if verify_digest and endpoint.sha256:
        from admetus.data.download import sha256_file

        if not path.is_file():
            raise InputDataError(
                f"dataset file is missing: {path}. Run '{fetch_command}' first."
            )
        actual = sha256_file(path)
        if actual != endpoint.sha256:
            raise InputDataError(
                f"{endpoint.key}: the dataset on disk does not match the digest pinned in the "
                f"registry, so it is not the data any model was trained on.\n"
                f"  pinned: {endpoint.sha256}\n"
                f"  found:  {actual}\n"
                f"  file:   {path}\n\n"
                f"Re-fetch it with '{fetch_command} --endpoint "
                f"{endpoint.key} --overwrite'."
            )
    if endpoint.dataset_format == "parquet":
        header, rows = _read_parquet(path, fetch_command, _declared_columns(endpoint))
    else:
        header, rows = _read_rows(path, fetch_command)
    n_raw = len(rows)

    # A registry entry that names its columns is believed over the candidate lists:
    # the OpenADMET depositions use names no TDC file does, and a silent fallback to
    # the row index for the identifier would make `fold_signature` -- and through it
    # every tuning study name -- depend on file order rather than on which rows the
    # fold holds.
    declared = endpoint.datafile
    smiles_at = _declared_or_pick(header, declared.smiles_column if declared else None,
                                  SMILES_COLUMNS, "structure", path)
    if declared is not None and declared.id_column:
        id_at = _declared_or_pick(header, declared.id_column, ID_COLUMNS, "identifier", path)
    else:
        try:
            id_at = _pick(header, ID_COLUMNS, "identifier", path)
        except InputDataError:
            id_at = None

    if endpoint.label_name:
        if endpoint.label_name not in header:
            raise InputDataError(
                f"{path.name} has no label column {endpoint.label_name!r}. "
                f"Available: {[h for h in header if h not in SMILES_COLUMNS + ID_COLUMNS]}"
            )
        label_at = header.index(endpoint.label_name)
    else:
        label_at = _pick(header, LABEL_COLUMNS, "label", path)

    species_at = header.index("Species") if endpoint.species_filter and "Species" in header else None
    if endpoint.species_filter and species_at is None:
        raise InputDataError(
            f"{path.name} declares a species filter but has no Species column; header is {header}"
        )

    ids: list[str] = []
    smiles: list[str] = []
    labels: list[float] = []
    n_wrong_species = 0
    n_missing_label = 0
    n_short_row = 0
    widest = max(smiles_at, label_at, species_at or 0, id_at or 0)

    for position, row in enumerate(rows):
        if len(row) <= widest:
            n_short_row += 1
            continue
        if species_at is not None and row[species_at].strip().strip('"') != endpoint.species_filter:
            n_wrong_species += 1
            continue
        label = _parse_label(row[label_at], endpoint.task)
        if math.isnan(label):
            n_missing_label += 1
            continue
        structure = row[smiles_at].strip().strip('"')
        if not structure:
            n_missing_label += 1
            continue
        ids.append(row[id_at].strip().strip('"') if id_at is not None else str(position))
        smiles.append(structure)
        labels.append(label)

    if n_short_row:
        log.warning("%s: skipped %d row(s) with too few fields", endpoint.key, n_short_row)

    # Rows are kept as published. Collapsing duplicate structures -- taking the
    # median for regression, dropping groups whose labels disagree -- was an
    # addition: the reference implementation builds its library row by row and
    # splits whatever that gives. Two rows with the same structure now land where
    # the random split puts them, which is also what the published benchmark does
    # with its own splits.
    dataset = Dataset(
        key=endpoint.key,
        ids=ids,
        smiles=smiles,
        y=np.asarray(labels, dtype=np.float64),
        task=endpoint.task,
        provenance={
            "path": str(path),
            "header": header,
            "n_raw_rows": n_raw,
            "n_wrong_species": n_wrong_species,
            "n_missing_label": n_missing_label,
            "n_short_row": n_short_row,
            "n_rows": len(smiles),
            "label_column": endpoint.label_name or header[label_at],
            "species_filter": endpoint.species_filter,
        },
    )
    _check_labels(dataset, endpoint, n_raw)
    return dataset


def _check_labels(dataset: Dataset, endpoint: Endpoint, n_raw: int) -> None:
    """Assert the label column is what the endpoint claims, and warn on a row-count change."""
    if len(dataset) == 0:
        raise InputDataError(f"{endpoint.key}: no usable rows after normalization")

    if not np.all(np.isfinite(dataset.y)):
        raise InputDataError(f"{endpoint.key}: labels contain non-finite values after normalization")

    if endpoint.task == "classification":
        unexpected = set(np.unique(dataset.y)) - {0.0, 1.0}
        if unexpected:
            raise InputDataError(
                f"{endpoint.key} is classification but labels include {sorted(unexpected)}"
            )
        if dataset.n_positive == 0 or dataset.n_positive == len(dataset):
            raise InputDataError(f"{endpoint.key}: labels are all one class, nothing to learn")

    if endpoint.transform and np.any(dataset.y < 0):
        raise InputDataError(
            f"{endpoint.key} declares transform {endpoint.transform!r} but has negative labels"
        )

    bad = dataset.provenance["n_missing_label"]
    if n_raw and bad / n_raw > MAX_BAD_LABEL_FRACTION and not endpoint.label_name:
        log.warning(
            "%s: %d of %d rows had no usable label (%.1f%%). Check the label column.",
            endpoint.key, bad, n_raw, 100 * bad / n_raw,
        )

    expected = endpoint.expected_rows
    if expected is not None and len(dataset) != expected:
        log.warning(
            "%s: normalized to %d rows, registry expects %d. The published dataset may have "
            "been revised; the actual count is recorded in the bundle.",
            endpoint.key, len(dataset), expected,
        )


__all__ = ["Dataset", "load"]
