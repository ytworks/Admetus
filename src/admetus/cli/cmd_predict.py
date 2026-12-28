"""``admetus predict``: add prediction columns to a CSV."""

from __future__ import annotations

import contextlib
import tempfile
from collections import Counter
from pathlib import Path

import click

from admetus.bundle.load import available, load
from admetus.cli.options import (
    all_option,
    default_jobs,
    default_models_dir,
    emit,
    endpoint_option,
    json_option,
    models_dir_option,
    run_guarded,
    setup_logging,
    write_report,
)
from admetus.data.registry import resolve_keys
from admetus.errors import EXIT_PARTIAL_FAILURE, ModelError, UsageError
from admetus.logging import get_logger
from admetus.predict import runner

log = get_logger("cli.predict")

#: Rows that `--json` will carry inline. A JSON document holding a ten-million-row
#: CSV is not a useful object, so a larger run is told to write a file instead of
#: being silently truncated.
MAX_JSON_ROWS = 10_000


@click.command("predict")
@click.option("-i", "--input", "source", type=click.Path(path_type=Path), default=None,
              help="Input CSV. All columns other than SMILES are passed through unchanged.")
@click.option("--smiles", "inline", multiple=True, metavar="SMILES",
              help="Predict these structures directly instead of reading a file. Repeatable.")
@click.option("-o", "--output", "destination", type=click.Path(path_type=Path), default=None,
              help="Output CSV. Omit to write to standard output.")
@endpoint_option
@all_option
@models_dir_option
@click.option("--smiles-column", default=None, help="Name of the SMILES column. Detected when omitted.")
@click.option("--jobs", type=int, default=None,
              help="Worker processes. Positive values override automatic selection by uncached molecule count.")
@click.option("--chunksize", type=int, default=runner.DEFAULT_CHUNK_SIZE, show_default=True,
              help="Rows read, deduplicated and written per pass.")
@click.option("--batch-size", type=int, default=64, show_default=True,
              help="Molecules per worker task.")
@click.option("--memo-size", type=int, default=runner.DEFAULT_MEMO_SIZE, show_default=True,
              help="Distinct molecules remembered across chunks.")
@click.option("--column-prefix", default="", help="Prefix every added column, e.g. admet_.")
@click.option("--on-collision", type=click.Choice(["suffix", "error", "replace"]), default="suffix",
              show_default=True, help="What to do when an added column name already exists.")
@click.option("--on-ragged", type=click.Choice(["error", "pad"]), default="error", show_default=True,
              help="What to do with a row whose field count differs from the header.")
@click.option("--strict", is_flag=True, help="Exit non-zero if any molecule fails.")
@click.option("--max-failures", type=int, default=None, help="Stop after this many failed molecules.")
@click.option("--sep", default=None, help="Field delimiter. Detected when omitted.")
@click.option("--encoding", default="utf-8", show_default=True, help="Text encoding of the input.")
@click.option("--report", "report_path", type=click.Path(path_type=Path), default=None,
              help="Write a JSON report here, even if the run fails.")
@json_option
@click.pass_context
def predict_command(
    ctx: click.Context,
    source: Path | None,
    inline: tuple[str, ...],
    destination: Path | None,
    endpoints: tuple[str, ...],
    select_all: bool,
    models_dir: Path | None,
    smiles_column: str | None,
    jobs: int | None,
    chunksize: int,
    batch_size: int,
    memo_size: int,
    column_prefix: str,
    on_collision: str,
    on_ragged: str,
    strict: bool,
    max_failures: int | None,
    sep: str | None,
    encoding: str,
    report_path: Path | None,
    as_json: bool,
) -> None:
    """Predict ADMET properties for every row of a CSV.

    --all selects installed endpoints in registry order.

    Columns other than SMILES are written back byte for byte: quoting, line
    endings, encoding and column order are all preserved, and the prediction
    columns are appended at the end.

    A molecule that cannot be parsed yields empty prediction cells and a reason in
    the admetus_error column. That is not a failure of the run, so the exit code
    stays 0 unless --strict is given or every row failed.
    """
    setup_logging(ctx)

    selected_keys: list[str] = []

    def body() -> tuple[runner.Report, list[dict] | None]:
        directory = Path(models_dir or default_models_dir())
        present = set(available(directory))
        if not present:
            raise ModelError(
                f"no model bundles in {directory}. Train one with "
                "'admetus train --endpoint dili', or point --models-dir at a directory "
                "that has them."
            )

        selected = resolve_keys(endpoints, select_all)
        selected_keys.extend(e.key for e in selected if not select_all or e.key in present)
        if not selected_keys:
            raise ModelError(f"no registered model bundles in {directory}")
        missing = [key for key in selected_keys if key not in present]
        if missing:
            raise ModelError(
                f"no bundle for {missing} in {directory}. "
                f"Available: {sorted(present)}"
            )
        models = [load(str(directory / key)) for key in selected_keys]
        if inline and source is not None:
            raise UsageError("pass either -i/--input or --smiles, not both")

        # `--json` with no -o has to hold every row to put it in the document, so the
        # cap belongs to the run rather than to the reporting afterwards. Checked at
        # the end, a 10,001-row input finished every prediction, wrote a report saying
        # ok with 10,001 rows, threw the predictions away and exited 2: work paid for,
        # nothing delivered, and a report that disagreed with the outcome.
        inline_json = as_json and destination is None
        options = runner.Options(
            smiles_column=smiles_column,
            jobs=jobs if jobs is not None else default_jobs(),
            chunk_size=chunksize,
            batch_size=batch_size,
            memo_size=memo_size,
            column_prefix=column_prefix,
            on_collision=on_collision,
            on_ragged=on_ragged,
            strict=strict,
            max_failures=max_failures,
            sep=sep,
            encoding=encoding,
            max_rows=MAX_JSON_ROWS if inline_json else None,
        )

        # Temporary input and output exist only inside this block, including
        # preflight and conversion failures. Reports use the original CLI paths.
        with contextlib.ExitStack() as stack:
            input_path, out_path = source, destination
            if inline or inline_json:
                work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                if inline:
                    input_path = work / "smiles.csv"
                    with input_path.open("w", encoding="utf-8", newline="") as handle:
                        handle.write("smiles\n")
                        for text in inline:
                            escaped = text.replace('"', '""')
                            handle.write(f'"{escaped}"\n')
                if inline_json:
                    out_path = work / "predictions.csv"
                    if input_path is not None:
                        _refuse_unrepresentable_header(input_path, options, models)
            report = runner.run(input_path, out_path, models, options)
            rows = _rows_from_csv(out_path, report, options) if inline_json else None
            return report, rows

    def guarded() -> None:
        """Write one final report, keeping the original error if reporting also fails."""
        try:
            report, rows = body()
        except BaseException as exc:
            if report_path is not None:
                try:
                    write_report(report_path, _failure_payload(exc, selected_keys, source))
                except OSError as report_exc:
                    log.error("could not write the report to %s: %s", report_path, report_exc)
            raise

        payload = _report_payload(report, selected_keys, source, destination)
        failed = report.all_failed or bool(strict and report.n_failed)
        if failed:
            payload = {
                **payload,
                "ok": False,
                "exit_code": EXIT_PARTIAL_FAILURE,
                "failure": "every row failed" if report.all_failed else
                           "--strict was given and at least one molecule failed",
            }
        write_report(report_path, payload)
        if as_json:
            # The on-disk report carries status and counts only.
            emit({**payload, "predictions": rows} if rows is not None else payload)
        elif destination is not None:
            click.echo(
                f"{report.n_rows} row(s), {report.n_unique_canonical} distinct molecule(s), "
                f"{report.n_failed} failed -> {destination}",
                err=True,
            )
        if failed:
            raise SystemExit(EXIT_PARTIAL_FAILURE)

    run_guarded(guarded, as_json=as_json)


def _failure_payload(exc: BaseException, selected_keys: list[str], source: Path | None) -> dict:
    """What ``--report`` gets when the command refuses rather than runs."""
    return {
        "ok": False,
        "error": str(exc),
        "error_type": type(exc).__name__,
        "input": str(source) if source else None,
        "output": None,
        "endpoints": selected_keys,
        "predictions_written": False,
    }


def _refuse_unrepresentable_header(source: Path, options: runner.Options, models) -> None:
    """Check the final JSON keys before inference, including generated columns."""
    from admetus.predict import csvio

    dialect = csvio.sniff(source, encoding=options.encoding, sep=options.sep)
    with contextlib.closing(csvio.read_records(source, dialect)) as records:
        header = next(records, None)
    if header is not None:
        added = runner.added_columns(header.fields, models, options)
        _check_json_keys([*header.fields, *added])


def _check_json_keys(header: list[str]) -> None:
    repeated = sorted(name for name, count in Counter(header).items() if count > 1)
    if repeated:
        raise UsageError(
            f"the output repeats the column name(s) {', '.join(repr(r) for r in repeated)}, which "
            "cannot be represented as JSON objects without dropping a value. Pass -o/--output to "
            "write the CSV, which keeps every column, and --json then prints the report alone."
        )


def _coerce(value: str):
    """Type one generated cell for JSON: empty is null, the flag is a boolean.

    Only the columns this run added are typed. A passthrough column stays the exact
    string it was, because reformatting someone's data is the one thing the CSV path
    promises not to do.
    """
    if value == "":
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    try:
        return float(value)
    except ValueError:
        return value


def _rows_from_csv(path: Path, report, options: runner.Options) -> list[dict]:
    """Read the written CSV back as JSON rows.

    A JSON object is keyed by name, so a duplicate column name cannot survive it: the
    second value overwrote the first, which turned the header ``smiles,note,note``
    into a row carrying only the last ``note``. Losing input data to make a
    convenience shape is worse than refusing the shape, and the CSV path keeps every
    column, so that is where such a file is sent.

    Raises:
        UsageError: The header repeats a column name.
    """
    from admetus.predict import csvio

    dialect = csvio.sniff(path, encoding=options.encoding, sep=options.sep)
    records = csvio.read_records(path, dialect)
    header = next(records).fields
    _check_json_keys(header)
    added = set(report.added_columns)
    rows: list[dict] = []
    for record in records:
        rows.append({
            name: (_coerce(value) if name in added else value)
            for name, value in zip(header, record.fields)
        })
    return rows


def _report_payload(report, selected_keys: list[str], source, destination) -> dict:
    """Assemble the report document."""
    return {
        "ok": not report.all_failed,
        "input": str(source) if source else None,
        "output": str(destination) if destination else "-",
        "endpoints": selected_keys,
        "added_columns": report.added_columns,
        "molecules": {
            "n_rows": report.n_rows,
            "n_unique_raw": report.n_unique_raw,
            "n_unique_canonical": report.n_unique_canonical,
            "n_featurized": report.n_featurized,
            "n_failed": report.n_failed,
            "n_standardization_changed": report.n_standardization_changed,
            "n_memo_hits": report.n_memo_hits,
        },
        "per_endpoint": report.endpoints,
        "failure_reasons": report.failure_reasons,
        "failures": report.failures,
        "failures_truncated": report.n_failed > len(report.failures),
        "all_failed": report.all_failed,
        "timings_s": report.timings,
        "throughput_rows_per_s": (
            round(report.n_rows / report.timings["total"], 1)
            if report.timings.get("total") else None
        ),
    }


__all__ = ["predict_command"]
