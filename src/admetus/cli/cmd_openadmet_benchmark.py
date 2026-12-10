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
from admetus.errors import UsageError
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
def fetch_command(ctx, endpoints, select_all, data_dir, overwrite, as_json) -> None:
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
@click.option("--report", type=click.Path(path_type=Path), default=None, help="Write a JSON report here.")
@json_option
@click.pass_context
def run_command(ctx, endpoints, select_all, data_dir, folds, seeds, tune, time_budget,
                jobs, work_dir, report, as_json) -> None:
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

        directory = Path(data_dir or default_data_dir(source_of(ctx))) / "challenges"
        chosen = _selected(endpoints, select_all)
        rows = []
        for key in chosen:
            challenge = splits.get_challenge(key)
            split = splits.load_challenge_split(key, directory)
            result = official.run_endpoint(
                challenge.endpoint(),
                split,
                seeds=CHALLENGE_SEEDS[:seeds],
                folds=folds,
                tune=tune,
                time_budget=time_budget if time_budget else tuning.DEFAULT_TIME_BUDGET_SECONDS,
                num_threads=jobs,
                work_dir=Path(work_dir) / key if work_dir else None,
            )
            row = result.to_dict()
            row["leaderboard"] = challenge.leaderboard
            row["n_test_published"] = challenge.n_test
            rows.append(row)
            if not as_json:
                click.echo(result.describe())

        payload = {"ok": True, "n_endpoints": len(rows), "results": rows}
        write_report(report, payload)
        if as_json:
            emit(payload)

    run_guarded(body, as_json=as_json)


__all__ = ["openadmet_benchmark_group"]
