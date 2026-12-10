"""``admetus openadmet benchmark``: the protocol a public leaderboard can be read against.

Separate from ``admetus openadmet evaluate`` for the same reason the TDC pair is
separate. ``evaluate`` reads the held-out score a bundle recorded on this project's
own random 20%, which is comparable with nothing outside this project. This trains
on a published training split and scores a published test set once per seed, which
is what the leaderboard's entrants did.

Only endpoints with a published split are offered, and asking for any other is
refused rather than approximated. Today that is the PXR blind challenge alone. A
score against a partition this project invented would not be comparable with the
leaderboard, and printed in the same table it would be read as though it were.
"""

from __future__ import annotations

import time
from pathlib import Path

import click

from admetus.cli.options import (
    data_dir_option,
    emit,
    json_option,
    run_guarded,
    setup_logging,
    source_of,
    write_report,
)
from admetus.data import openadmet_splits as splits
from admetus.data.openadmet_splits import CHALLENGE_SEEDS, CHALLENGES
from admetus.errors import AdmetusError, UsageError
from admetus.logging import get_logger
from admetus.train import official, tuning

log = get_logger("cli.openadmet.benchmark")

challenge_option = click.option(
    "--endpoint", "endpoints", multiple=True, metavar="KEY",
    help=f"Challenge to run. Repeatable. Published splits: {', '.join(sorted(CHALLENGES))}.",
)


def _selected(endpoints: tuple[str, ...], select_all: bool) -> list[str]:
    """Which challenges to run, refusing anything without a published split."""
    if select_all:
        return sorted(CHALLENGES)
    if not endpoints:
        raise UsageError(
            "no challenge selected; pass --endpoint KEY (repeatable) or --all. "
            f"Published splits: {', '.join(sorted(CHALLENGES))}."
        )
    for key in endpoints:
        splits.get_challenge(key)
    return list(endpoints)


@click.group("benchmark")
def openadmet_benchmark_group() -> None:
    """Score against a published challenge split, for comparison with its leaderboard."""


@openadmet_benchmark_group.command("fetch")
@challenge_option
@click.option("--all", "select_all", is_flag=True, help="Fetch every published split.")
@data_dir_option
@click.option("--overwrite", is_flag=True, help="Fetch again even when the files are present.")
@json_option
@click.pass_context
def fetch_command(
    ctx: click.Context,
    endpoints: tuple[str, ...],
    select_all: bool,
    data_dir: Path | None,
    overwrite: bool,
    as_json: bool,
) -> None:
    """Download a challenge's published split, verifying each file against its digest.

    The URLs are pinned to a dataset revision, not to a branch. The challenge's own
    changelog records a SMILES correction, so a copy taken from the moving branch
    before that date is a different dataset under the same name.
    """
    setup_logging(ctx)

    def body() -> None:
        from admetus.cli.options import default_data_dir

        directory = Path(data_dir or default_data_dir(source_of(ctx))) / "challenges"
        directory.mkdir(parents=True, exist_ok=True)
        results = []
        for key in _selected(endpoints, select_all):
            paths = splits.fetch_challenge(key, directory, overwrite=overwrite)
            results.append({"endpoint": key, "files": [str(p) for p in paths]})
            if not as_json:
                click.echo(f"{key:<12} {len(paths)} file(s) in {directory}")
        if as_json:
            emit({"ok": True, "directory": str(directory), "results": results})

    run_guarded(body, as_json=as_json)


@openadmet_benchmark_group.command("run")
@challenge_option
@click.option("--all", "select_all", is_flag=True, help="Run every published split.")
@data_dir_option
@click.option("--folds", type=int, default=3, show_default=True, help="Folds inside the training split.")
@click.option("--seeds", type=int, default=len(CHALLENGE_SEEDS), show_default=True, help="How many seeds.")
@click.option("--tune/--no-tune", default=True, show_default=True, help="Tune within each seed.")
@click.option("--time-budget", type=int, default=None, help="Tuning seconds per fold.")
@click.option("--jobs", type=int, default=0, help="LightGBM threads. 0 lets it choose.")
@click.option("--work-dir", type=click.Path(path_type=Path), default=None,
              help="Where each seed's tuning study is kept, so a long run resumes.")
@click.option("--bootstrap", type=int, default=2000, show_default=True,
              help="Resamples of the scored compounds, for an interval comparable with a "
                   "leaderboard that quotes one.")
@click.option("--report", type=click.Path(path_type=Path), default=None, help="Write a JSON report here.")
@json_option
@click.pass_context
def run_command(
    ctx: click.Context,
    endpoints: tuple[str, ...],
    select_all: bool,
    data_dir: Path | None,
    folds: int,
    seeds: int,
    tune: bool,
    time_budget: int | None,
    jobs: int,
    work_dir: Path | None,
    bootstrap: int,
    report: Path | None,
    as_json: bool,
) -> None:
    """Train on the published training split and score the published test set.

    Each seed is tuned inside its own run. Reusing hyperparameters tuned on another
    partition would put the challenge's test compounds inside the search, which is
    the comparison this protocol exists to prevent.

    No bundle is written. This reports a score; the bundle that ships is the one
    'admetus openadmet train' writes from the catalogs.
    """
    setup_logging(ctx)

    def body() -> None:
        from admetus.cli.options import default_data_dir

        chosen = _selected(endpoints, select_all)
        if not 1 <= seeds <= len(CHALLENGE_SEEDS):
            raise UsageError(f"--seeds must be between 1 and {len(CHALLENGE_SEEDS)}")
        directory = Path(data_dir or default_data_dir(source_of(ctx))) / "challenges"
        chosen_seeds = CHALLENGE_SEEDS[:seeds]
        # `is not None`, not truthiness: `--time-budget 0` is a request for no budget
        # and must not silently become the 900-second default.
        budget = time_budget if time_budget is not None else tuning.DEFAULT_TIME_BUDGET_SECONDS
        started = time.time()

        rows = []
        failed = []
        for key in chosen:
            challenge = splits.get_challenge(key)
            try:
                split = splits.load_challenge_split(key, directory)
                result = official.run_endpoint(
                    challenge.endpoint(),
                    split,
                    seeds=chosen_seeds,
                    folds=folds,
                    tune=tune,
                    time_budget=budget if tune else None,
                    num_threads=jobs,
                    # The challenge's own seed count, not the TDC group's. They are
                    # both five today, so comparability would be right by coincidence
                    # and wrong the moment either moved.
                    protocol_seeds=len(CHALLENGE_SEEDS),
                    bootstrap_resamples=bootstrap,
                    work_dir=Path(work_dir) / key if work_dir else None,
                )
            except AdmetusError as exc:
                log.error("%s: %s", key, exc)
                failed.append({"endpoint": key, "error": str(exc)})
                continue
            row = result.to_dict()
            row["challenge"] = key
            row["leaderboard"] = challenge.leaderboard
            row["leaderboard_metric"] = challenge.leaderboard_metric
            row["leaderboard_spread"] = challenge.leaderboard_spread
            # The scored rows matching is necessary and not sufficient. Until the
            # metric and the interval are computed the organisers' way, a number from
            # here is read beside theirs, not placed among them.
            if challenge.not_comparable_because:
                row["comparable_with_leaderboard"] = False
                row["not_comparable_because"] = (
                    list(row.get("not_comparable_because") or [])
                    + list(challenge.not_comparable_because)
                )
            row["scored_files"] = [f.name for f in challenge.scored]
            row["n_train_published"] = challenge.n_train_published
            row["n_test_published"] = challenge.n_test
            rows.append(row)
            if not as_json:
                click.echo(result.describe())

        payload = {
            # Reported, not requested. A run that asked for five seeds and completed
            # two is not an ok run, and the TDC command carries a comment saying so
            # because it shipped that bug once.
            "ok": not failed and bool(rows) and all(r["n_seeds"] == len(chosen_seeds) for r in rows),
            "protocol": "published challenge split: train on the published training set, score its test set",
            "n_comparable": sum(1 for r in rows if r["comparable_with_leaderboard"]),
            "seeds": list(chosen_seeds),
            "seeds_requested": len(chosen_seeds),
            "complete_protocol": not failed and bool(rows)
            and all(r["n_seeds"] == len(CHALLENGE_SEEDS) for r in rows),
            "bootstrap_resamples": bootstrap,
            "tuned_per_seed": tune,
            "time_budget_seconds_per_fold": budget if tune else None,
            "tuning_runs_per_endpoint": folds * len(chosen_seeds) if tune else 0,
            "n_endpoints": len(rows),
            "results": rows,
            "failed": failed,
            "seconds": round(time.time() - started, 1),
        }
        write_report(report, payload)
        if as_json:
            emit(payload)
        elif failed:
            for entry in failed:
                click.echo(f"FAILED {entry['endpoint']}: {entry['error']}", err=True)

        # A seed that did not complete is a failure of the request, whichever list it
        # landed in. The report and the exit status have to say the same thing: this
        # is the one command whose output is put beside a third party's leaderboard.
        short = [r for r in rows if r["n_seeds"] != len(chosen_seeds)]
        if failed or short or not rows:
            for entry in short:
                click.echo(
                    f"INCOMPLETE {entry['endpoint']}: {entry['n_seeds']} of "
                    f"{len(chosen_seeds)} seed(s) completed",
                    err=True,
                )
            raise SystemExit(2)

    run_guarded(body, as_json=as_json)


__all__ = ["openadmet_benchmark_group"]
