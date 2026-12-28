"""Running prediction over a CSV.

The shape of the work, and why:

* **Featurize each distinct molecule once per feature space and serve every
  endpoint from it.** The published bundles share one space.
* **Deduplicate within a chunk, plus a bounded memo across chunks.** A dictionary
  covering a ten-million-row file would need gigabytes; a chunk-local map plus a
  capped recent-molecules cache is bounded and catches the repeats that matter.
* **Stream in chunks and append as you go**, so memory follows the chunk size
  rather than the file size.
* **Write to a temporary file and rename at the end.** A truncated CSV that looks
  like a result is worse than no file.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from admetus.bundle.load import LoadedModel
from admetus.chem.featurizer import build_csr
from admetus.chem.parallel import DEFAULT_BATCH_SIZE, Featurizer, resolve_jobs
from admetus.errors import InputDataError
from admetus.logging import get_logger, progress_disabled
from admetus.predict import csvio
from admetus.predict.distinct import DistinctCount
from admetus.train import prune

log = get_logger("predict")

#: Rows read, deduplicated and written per pass.
DEFAULT_CHUNK_SIZE = 50_000

#: Distinct molecules remembered across chunks.
DEFAULT_MEMO_SIZE = 200_000

#: What an unpredictable row is written as.
EMPTY = ""


@dataclass
class Options:
    """How a prediction run should behave."""

    smiles_column: str | None = None
    jobs: int | None = None
    chunk_size: int = DEFAULT_CHUNK_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    memo_size: int = DEFAULT_MEMO_SIZE
    column_prefix: str = ""
    on_collision: str = "suffix"
    on_ragged: str = "error"
    strict: bool = False
    max_failures: int | None = None
    sep: str | None = None
    encoding: str = "utf-8"
    precision: int = 6
    #: Stop with an error once the input passes this many rows. Set by the caller
    #: that has to hold every row in memory afterwards, so the refusal lands before
    #: the work rather than after it.
    max_rows: int | None = None


@dataclass
class Report:
    """What a run did, for ``--report``.

    Unique counts span the file. Raw inputs include failures. Canonical SMILES
    count only successful featurizations. A molecule processed again after
    cache eviction contributes again to n_featurized, but not to unique counts.
    Endpoint counts refer to output rows with a prediction, including cache hits.
    """

    n_rows: int = 0
    n_unique_raw: int = 0
    n_unique_canonical: int = 0
    n_featurized: int = 0
    n_failed: int = 0
    n_standardization_changed: int = 0
    n_memo_hits: int = 0
    failures: list[dict[str, Any]] = field(default_factory=list)
    failure_reasons: dict[str, int] = field(default_factory=dict)
    endpoints: list[dict[str, Any]] = field(default_factory=list)
    added_columns: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    #: Every row failed. Reported rather than raised, so the report survives.
    all_failed: bool = False

    def record_failure(self, row: int, smiles: str, reason: str, cap: int = 100) -> None:
        """Count a failure, keeping a capped sample of the detail."""
        self.n_failed += 1
        key = reason.split(":")[0].strip()[:80]
        self.failure_reasons[key] = self.failure_reasons.get(key, 0) + 1
        if len(self.failures) < cap:
            self.failures.append({"row": row, "smiles": smiles, "reason": reason})


def column_names(model: LoadedModel, options: Options) -> list[str]:
    """The columns one endpoint contributes, in order.

    The spread column is named for the space it lives in. A standard deviation of
    log-scale predictions is not a standard deviation in L/kg or hours, and naming
    it ``_ens_sd`` on a log endpoint would invite exactly that misreading.
    """
    prefix = options.column_prefix
    base = f"{prefix}{model.key}"
    names = [base]
    names.append(f"{base}_sd_log10" if model.transform.is_log else f"{base}_ens_sd")
    return names


def added_columns(header: list[str], models: list[LoadedModel], options: Options) -> list[str]:
    """Resolve the same output names for JSON preflight and CSV writing."""
    wanted = [name for model in models for name in column_names(model, options)]
    wanted.append(f"{options.column_prefix}admetus_error")
    return csvio.unique_names(header, wanted, options.on_collision)


def _format(value: float, precision: int) -> str:
    """Render a number for the CSV, or an empty field when it is not finite."""
    if value is None or not np.isfinite(value):
        return EMPTY
    return f"{value:.{precision}g}"


@dataclass(frozen=True)
class SpecGroup:
    """Endpoints that share one feature space, and where their columns go.

    ``positions`` indexes into the caller's ``models`` list rather than into the
    group, because the output column order follows the endpoints the caller asked
    for and two endpoints of the same group need not be adjacent in it.
    """

    spec: Any
    positions: tuple[int, ...]


def spec_groups(models: list[LoadedModel]) -> list[SpecGroup]:
    """Group models by feature space, in the order the spaces first appear."""
    order: list[str] = []
    found: dict[str, list[int]] = {}
    specs: dict[str, Any] = {}
    for position, model in enumerate(models):
        digest = model.spec.spec_sha256
        if digest not in found:
            order.append(digest)
            found[digest] = []
            specs[digest] = model.spec
        found[digest].append(position)
    return [SpecGroup(spec=specs[d], positions=tuple(found[d])) for d in order]


@dataclass
class EndpointOutput:
    """One endpoint's columns for a chunk of distinct molecules."""

    values: list[list[str]]
    n_predicted: int


def predict_block(model: LoadedModel, matrix, options: Options) -> EndpointOutput:
    """Predict one endpoint over a block of featurized molecules."""
    narrowed = prune.apply_basis(matrix, model.basis)
    stacked = np.column_stack([b.predict(narrowed) for b in model.boosters])
    # The mean across the fold models and their spread, which is what the reference
    # implementation reports as Predict and Confidence. No calibration and no clamp.
    value = stacked.mean(axis=1)
    spread = stacked.std(axis=1)

    precision = options.precision
    rows = [
        [_format(value[i], precision), _format(spread[i], precision)]
        for i in range(matrix.shape[0])
    ]
    return EndpointOutput(values=rows, n_predicted=matrix.shape[0])


def run(
    source: Path | None,
    destination: Path | None,
    models: list[LoadedModel],
    options: Options,
) -> Report:
    """Predict every endpoint over a CSV and append the columns.

    Args:
        source: Input path, or ``None`` to read standard input.
        destination: Output path, or ``None`` to write standard output.
        models: Loaded models, in output column order.
        options: Run options.

    Returns:
        The :class:`Report`.

    Raises:
        InputDataError: The input is unusable or a requested limit is exceeded.
    """
    if not models:
        raise InputDataError("no models selected")
    started = time.time()
    report = Report()

    groups = spec_groups(models)
    if len(groups) > 1:
        log.info(
            "%d feature space(s) among the selected endpoints (%s); each chunk is featurized "
            "once per space",
            len(groups),
            ", ".join(f"{g.spec.feature_set}x{len(g.positions)}" for g in groups),
        )

    if source is None:
        raise InputDataError("reading from standard input is not supported yet; pass -i PATH")

    dialect = csvio.sniff(source, encoding=options.encoding, sep=options.sep)
    records = csvio.read_records(source, dialect)
    try:
        header = next(records)
    except StopIteration:
        raise InputDataError(f"{source} has no header row") from None

    smiles_at = csvio.find_column(header.fields, options.smiles_column)
    per_model = [column_names(model, options) for model in models]
    resolved = added_columns(header.fields, models, options)
    report.added_columns = resolved
    n_header = len(header.fields)
    ragged = csvio.RaggedPolicy(options.on_ragged)

    memo: OrderedDict[str, tuple[list[str], str | None]] = OrderedDict()
    endpoint_stats = [{"key": m.key, "n_predicted": 0} for m in models]
    prediction_columns = []
    offset = 0
    for names in per_model:
        prediction_columns.append(offset)
        offset += len(names)
    blank = [EMPTY] * (len(resolved) - 1)

    t_featurize = 0.0
    t_predict = 0.0

    with contextlib.ExitStack() as stack:
        out = stack.enter_context(
            csvio.Appender(destination, dialect, stdout=sys.stdout if destination is None else None)
        )
        raw_seen = stack.enter_context(contextlib.closing(DistinctCount(options.memo_size)))
        canonical_seen = stack.enter_context(contextlib.closing(DistinctCount(options.memo_size)))
        by_jobs: dict[int, list[Featurizer]] = {}
        out.write(header, resolved)

        for chunk in _chunks(records, options.chunk_size):
            # How many empty fields each row needs before the appended columns,
            # so a short row's prediction lands in the column the header names.
            padding = [ragged.check(record, n_header, source) for record in chunk]
            report.n_rows += len(chunk)
            if options.max_rows is not None and report.n_rows > options.max_rows:
                raise InputDataError(
                    f"{source.name} has more than {options.max_rows} rows, which is too many to "
                    "return inline as JSON. Pass -o/--output to write the CSV, and --json then "
                    "prints the report alone."
                )

            raw = [
                record.fields[smiles_at].strip() if smiles_at < len(record.fields) else ""
                for record in chunk
            ]
            pending: dict[str, list[int]] = {}
            for position, text in enumerate(raw):
                if text in memo:
                    report.n_memo_hits += 1
                    memo.move_to_end(text)
                    continue
                pending.setdefault(text, []).append(position)

            distinct = list(pending)
            for text in distinct:
                raw_seen.add(text)
            # Only cache misses incur work. Delay pool creation until a chunk
            # needs it, and reuse it even if small chunks intervene.
            jobs = resolve_jobs(options.jobs, len(distinct))
            if distinct and jobs not in by_jobs:
                by_jobs[jobs] = [
                    stack.enter_context(Featurizer(group.spec, jobs=jobs, batch_size=options.batch_size))
                    for group in groups
                ]

            # Keep separate slots in case a molecule fails in one space only.
            slots: dict[str, list[list[str] | None]] = {
                text: [None] * len(models) for text in distinct
            }
            reasons_for: dict[str, list[str]] = {}

            for group_index, (group, featurizer) in enumerate(zip(groups, by_jobs.get(jobs, []))):
                spec = group.spec
                t0 = time.time()
                featurized = featurizer.run(distinct) if distinct else None
                t_featurize += time.time() - t0

                rows: list[np.ndarray] = []
                keys: list[str] = []
                if featurized is not None:
                    for offset, text in enumerate(distinct):
                        indices = featurized.indices[offset]
                        if indices is None:
                            reasons_for.setdefault(text, []).append(
                                featurized.reasons[offset] or "unknown failure"
                            )
                            continue
                        rows.append(indices)
                        keys.append(text)
                        canonical = featurized.canonical[offset]
                        if canonical is not None:
                            canonical_seen.add(canonical)
                        # Counted once per molecule, from the first space, so the
                        # figure stays a molecule count rather than a pass count.
                        if featurized.changed[offset] and group_index == 0:
                            report.n_standardization_changed += 1

                if not rows:
                    continue

                t0 = time.time()
                matrix = build_csr(rows, spec.n_features)
                for position in group.positions:
                    produced = predict_block(models[position], matrix, options)
                    for offset, text in enumerate(keys):
                        slots[text][position] = produced.values[offset]
                t_predict += time.time() - t0

            for text in distinct:
                filled = slots[text]
                # Distinct reasons in the order they were found: one line per row,
                # however many spaces the molecule failed in.
                reason = "; ".join(dict.fromkeys(reasons_for.get(text, []))) or None
                if all(cells is None for cells in filled):
                    memo[text] = (list(blank), reason or "unknown failure")
                else:
                    assembled: list[str] = []
                    for position, cells in enumerate(filled):
                        assembled.extend(
                            cells if cells is not None else [EMPTY] * len(per_model[position])
                        )
                    memo[text] = (assembled, reason)
                    report.n_featurized += 1
                memo.move_to_end(text)

            # Trimmed *after* the chunk is written, below. Trimming here evicted
            # results this chunk had just computed -- with --memo-size 1 and two
            # valid rows, the first row's prediction was dropped and the output
            # reported a cache eviction as a molecule failure. A memory limit is
            # about what is carried between chunks, not about what the current chunk
            # is allowed to produce.
            for position, record in enumerate(chunk):
                text = raw[position]
                pad = [EMPTY] * padding[position]
                entry = memo.get(text)
                if entry is None:
                    cells, reason = list(blank), "molecule was evicted from the cache"
                else:
                    cells, reason = entry
                if reason:
                    report.record_failure(record.number, text, reason)
                    if options.max_failures is not None and report.n_failed > options.max_failures:
                        raise InputDataError(
                            f"stopped after {report.n_failed} failed molecule(s), over the "
                            f"--max-failures limit of {options.max_failures}"
                        )
                out.write(record, [*pad, *cells, reason or EMPTY])
                for stats, column in zip(endpoint_stats, prediction_columns):
                    if cells[column]:
                        stats["n_predicted"] += 1

            # Now that every row of this chunk has been written, bound what is
            # carried into the next one.
            while len(memo) > options.memo_size:
                memo.popitem(last=False)

            if not progress_disabled():
                log.info("processed %d row(s)", report.n_rows)

        report.n_unique_raw = len(raw_seen)
        report.n_unique_canonical = len(canonical_seen)

    report.endpoints = endpoint_stats
    report.timings = {
        "featurize": round(t_featurize, 3),
        "predict": round(t_predict, 3),
        "total": round(time.time() - started, 3),
    }
    # Every row failing is recorded on the report rather than raised. Raising lost
    # the report: --report wrote no file, the reasons never reached the caller, and
    # the documented all-failed exit code (4) could not be returned because the CLI
    # never saw a result. The CLI decides the exit code from this flag.
    report.all_failed = bool(report.n_rows) and report.n_failed == report.n_rows
    if report.all_failed:
        log.error(
            "every one of the %d row(s) failed. Reasons: %s", report.n_rows, report.failure_reasons
        )
    return report


def _chunks(records, size: int):
    """Group an iterator of records into lists of at most ``size``."""
    batch: list[csvio.Record] = []
    for record in records:
        batch.append(record)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_MEMO_SIZE",
    "EndpointOutput",
    "Options",
    "Report",
    "SpecGroup",
    "added_columns",
    "column_names",
    "predict_block",
    "run",
    "spec_groups",
]
