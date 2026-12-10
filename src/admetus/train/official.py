"""The official benchmark protocol: the published split, five seeds, mean and spread.

The leaderboard's number is not one run. It is five runs that differ only in seed,
reported as a mean and a standard deviation over the published test set, and a single
run is therefore not comparable with it -- a run that happens to land well reads as an
improvement that five runs would not support.

What the seed moves here is the fold assignment inside the training portion, and
through it the hyperparameters and the ensemble. What it cannot move is the test set:
that is fixed by the archive, which is the point of the protocol.

Tuning inside each seed's run is the honest arrangement and the default. The
alternative -- reusing hyperparameters this project tuned on its own split of the full
dataset -- would select them with the official test compounds inside the search, which
is exactly the comparison the protocol exists to prevent. Running untuned is the
cheaper honest option and is reported as such: a floor, not a best effort.

The feature space needs no decision here any more. It used to: the registry carried
three measured per-endpoint overrides, and for an official-group endpoint the data
that chose them held the published test compounds -- 97 of Caco-2's 182 test rows, 102
of half-life's 135. Every endpoint now gets the same feature space, so there is nothing
left to leak through.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from admetus.data.benchmark import OFFICIAL_SEEDS, OfficialSplit
from admetus.data.registry import Endpoint
from admetus.errors import AdmetusError
from admetus.logging import get_logger
from admetus.train import tuning
from admetus.train.trainer import train_endpoint

#: The metrics a protocol result carries per seed. `metrics.evaluate` computes more
#: than the primary one, and a leaderboard that ranks on one and prints another
#: cannot be answered from the primary alone -- the PXR challenge ranks on MAE and
#: shows Spearman beside it. An allowlist rather than a type filter, so a row count
#: like `n_test` cannot arrive looking like a metric.
REPORTED_METRICS = frozenset({"mae", "rmse", "spearman", "pearson", "auroc", "auprc", "mcc"})

log = get_logger("train.official")


def _finite(values: dict[str, Any]) -> dict[str, Any]:
    """Drop non-finite numbers, which `json.dumps` would write as NaN or Infinity."""
    return {
        k: v for k, v in values.items()
        if not isinstance(v, float) or math.isfinite(v)
    }


@dataclass(frozen=True)
class SeedRun:
    """One seed's run against the published test set."""

    seed: int
    score: float
    n_test: int
    n_train: int
    seconds: float
    n_trials: int | None = None
    n_test_published: int = 0
    #: Every metric the task has, not just the primary one. `metrics.evaluate`
    #: computes them all anyway, and a leaderboard that ranks on one and prints
    #: another cannot be answered from the primary alone -- the PXR challenge ranks
    #: on MAE and shows Spearman beside it.
    metrics: dict[str, float] = field(default_factory=dict)
    #: The primary metric with its bootstrap interval over the scored compounds,
    #: when one was asked for. Empty otherwise.
    primary: dict[str, Any] = field(default_factory=dict)

    @property
    def scored_every_published_row(self) -> bool:
        """Whether every row of the published test set was scored.

        A molecule the featurizer cannot read drops out, and the mean is then over a
        subset of the published test set. Small -- 1,995 of solubility's 1,997 -- but
        it is the difference between a comparable number and a nearly comparable one.
        """
        return self.n_test_published > 0 and self.n_test == self.n_test_published

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "score": self.score,
            "n_test": self.n_test,
            "n_test_published": self.n_test_published,
            "n_train": self.n_train,
            "seconds": self.seconds,
            "n_trials": self.n_trials,
            "metrics": self.metrics,
            "primary": self.primary,
        }


@dataclass(frozen=True)
class OfficialResult:
    """The protocol's result for one endpoint.

    Attributes:
        key: Endpoint key.
        metric: The endpoint's official metric.
        runs: One entry per seed that completed.
        failures: Seeds that did not complete, with the reason.
        tuned: Whether each run tuned its own hyperparameters.
    """

    key: str
    metric: str
    runs: list[SeedRun]
    failures: list[dict[str, Any]] = field(default_factory=list)
    tuned: bool = True
    n_seeds_requested: int = len(OFFICIAL_SEEDS)
    #: How many seeds the protocol being run calls for. The TDC benchmark group's is
    #: five; a published challenge states its own. Carried rather than read from
    #: OFFICIAL_SEEDS so a protocol with a different count is judged against its own
    #: rule instead of the TDC one it happens to coincide with.
    protocol_seeds: int = len(OFFICIAL_SEEDS)

    @property
    def scores(self) -> np.ndarray:
        return np.asarray([r.score for r in self.runs], dtype=np.float64)

    @property
    def mean(self) -> float:
        """The leaderboard's own figure: each seed rounded, then the mean, rounded.

        TDC rounds every seed's metric to three decimals before averaging, uses the
        **population** standard deviation, and rounds the aggregate. Using unrounded
        scores and the sample deviation gave 0.9097 +/- 0.0040 where TDC's own
        aggregation of the same five results gives 0.910 +/- 0.003. The raw per-seed
        scores stay in the records.
        """
        if not self.runs:
            return float("nan")
        return float(np.round(np.round(self.scores, 3).mean(), 3))

    @property
    def sd(self) -> float:
        """Population standard deviation of the rounded per-seed scores, rounded."""
        if not self.runs:
            return float("nan")
        return float(np.round(np.round(self.scores, 3).std(ddof=0), 3))

    @property
    def mean_unrounded(self) -> float:
        """The plain mean of the raw scores, for anyone who wants it."""
        return float(self.scores.mean()) if self.runs else float("nan")

    @property
    def bootstrap_interval(self) -> tuple[float, float] | None:
        """The primary metric's interval over the scored compounds, averaged by seed.

        This is the quantity a leaderboard quoting a compound bootstrap can be read
        against. ``sd`` cannot: it is the spread over seeds, which resamples nothing
        and moves the fold assignment inside the training portion instead.
        """
        bounds = [
            (r.primary.get("ci_low"), r.primary.get("ci_high")) for r in self.runs
        ]
        if not bounds or any(lo is None or hi is None for lo, hi in bounds):
            return None
        return (
            statistics.fmean([float(lo) for lo, _ in bounds]),
            statistics.fmean([float(hi) for _, hi in bounds]),
        )

    @property
    def spread_comparable(self) -> bool:
        """Whether the interval this result carries is the leaderboard's quantity.

        The published PXR standings quote a bootstrap over the scored compounds.
        Reporting a seed spread beside it, as this project did, puts two different
        quantities in one column: the seed spread resamples nothing and comes out
        several times narrower. A result without a compound bootstrap may be read,
        but not placed beside theirs.
        """
        return self.bootstrap_interval is not None

    @property
    def comparable(self) -> bool:
        """Whether this result can sit beside the published leaderboard.

        Three things have to hold, and the first version of this asserted ``True``
        unconditionally -- including for a one-seed run, which the CLI supports, and
        for a result whose test set was not fully scored.
        """
        return (
            len(self.runs) == self.n_seeds_requested
            and self.n_seeds_requested == self.protocol_seeds
            and all(r.scored_every_published_row for r in self.runs)
            # The interval has to be theirs too, not only the rows.
            and self.spread_comparable
        )

    @property
    def why_not_comparable(self) -> list[str]:
        """What stops this result from being leaderboard-comparable, if anything."""
        reasons: list[str] = []
        if not self.spread_comparable:
            reasons.append(
                "the result carries no bootstrap over the scored compounds, so its "
                "spread is over seeds and is not the quantity the leaderboard quotes"
            )
        if self.n_seeds_requested != self.protocol_seeds:
            reasons.append(
                f"the protocol is {self.protocol_seeds} seeds and {self.n_seeds_requested} "
                "were requested"
            )
        if len(self.runs) != self.n_seeds_requested:
            reasons.append(f"{len(self.runs)} of {self.n_seeds_requested} seed(s) completed")
        short = [r for r in self.runs if not r.scored_every_published_row]
        if short:
            worst = min(short, key=lambda r: r.n_test)
            reasons.append(
                f"{worst.n_test} of {worst.n_test_published} published test row(s) were scored; "
                "the rest could not be featurized"
            )
        return reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.key,
            "metric": self.metric,
            # `null` rather than NaN when nothing completed: NaN is not JSON, and a
            # standard parser has to be able to read a failure report.
            "mean": self.mean if self.runs else None,
            "sd": self.sd if self.runs else None,
            "aggregation": "TDC: per-seed scores rounded to 3dp, population sd, result rounded",
            "mean_unrounded": self.mean_unrounded if self.runs else None,
            "n_seeds": len(self.runs),
            "protocol_seeds": self.protocol_seeds,
            "sd_is": "population sd over seeds, NOT a bootstrap over the scored compounds",
            "bootstrap_over_scored_compounds": (
                list(self.bootstrap_interval) if self.bootstrap_interval else None
            ),
            "seeds": [r.to_dict() for r in self.runs],
            "failures": self.failures,
            "tuned_per_seed": self.tuned,
            "n_seeds_requested": self.n_seeds_requested,
            "protocol": "published train_val/test split, one run per seed, mean and sd over seeds",
            "comparable_with_leaderboard": self.comparable,
            "not_comparable_because": self.why_not_comparable,
        }

    def describe(self) -> str:
        """One line, in the form the leaderboard uses, labelled when it is partial."""
        if not self.runs:
            return f"{self.key}: no seed completed"
        line = f"{self.key}: {self.metric} {self.mean:.4f} +/- {self.sd:.4f} over {len(self.runs)} seed(s)"
        if not self.comparable:
            line += f"  [not leaderboard-comparable: {'; '.join(self.why_not_comparable)}]"
        return line


def run_endpoint(
    endpoint: Endpoint,
    split: OfficialSplit,
    seeds: tuple[int, ...] = OFFICIAL_SEEDS,
    folds: int = 3,
    tune: bool = True,
    time_budget: int | None = tuning.DEFAULT_TIME_BUDGET_SECONDS,
    num_threads: int = 0,
    work_dir: Path | None = None,
    protocol_seeds: int | None = None,
    bootstrap_resamples: int = 0,
) -> OfficialResult:
    """Run the protocol for one endpoint.

    Each seed trains on the published training portion and is scored once on the
    published test set. Nothing is carried between seeds, so a run that fails costs
    only its own seed; the result records which seeds completed, because a mean over
    three seeds is not a mean over five and should not be read as one.

    Args:
        endpoint: Which endpoint.
        split: Its published split.
        seeds: Seeds to run. The protocol's own are 1 to 5.
        folds: Cross-validation folds inside the training portion.
        tune: Tune hyperparameters within each seed's run.
        time_budget: Wall-clock cap for tuning one seed, in seconds.
        num_threads: LightGBM threads.
        bootstrap_resamples: Resample the scored compounds this many times per seed,
            giving each seed's score an interval over the compounds. The spread over
            seeds is a different quantity -- it moves the fold assignment inside the
            training portion -- and a leaderboard quoting a compound bootstrap cannot
            be answered with it.
        protocol_seeds: How many seeds the protocol calls for, which decides whether
            the result may be called leaderboard-comparable. Defaults to the number
            requested, so a caller that does not have a protocol to answer to is not
            judged against the TDC group's five.
        work_dir: Where each seed's tuning study is kept, so a long run resumes.
            The models themselves are not saved: the protocol reports a score, and
            the bundle that ships is the one ``admetus train`` writes.

    Returns:
        The :class:`OfficialResult`.
    """
    protocol_seeds = protocol_seeds if protocol_seeds is not None else len(seeds)
    runs: list[SeedRun] = []
    failures: list[dict[str, Any]] = []
    for seed in seeds:
        started = time.time()
        seed_dir = Path(work_dir) / f"seed{seed}" if work_dir else None
        try:
            model = train_endpoint(
                endpoint,
                split.dataset,
                folds=folds,
                seed=seed,
                tune=tune,
                time_budget=time_budget,
                num_threads=num_threads,
                bootstrap_resamples=bootstrap_resamples,
                models_dir=seed_dir,
                holdout=split.holdout,
            )
        except AdmetusError as exc:
            log.error("%s seed %d: %s", endpoint.key, seed, exc)
            failures.append({"seed": seed, "error": str(exc)})
            continue
        score = float(model.test_metrics[endpoint.metric])
        trials = (model.cv_record or {}).get("n_trials")
        runs.append(
            SeedRun(
                seed=seed,
                score=score,
                n_test=int(model.provenance["n_test"]),
                n_train=int(model.provenance["n_train"]),
                seconds=round(time.time() - started, 1),
                n_trials=int(trials) if trials else None,
                n_test_published=split.n_test,
                primary=_finite(model.test_metrics.get("primary") or {}),
                # A metric that was not computed is left out, not emitted as NaN.
                # `json.dumps` writes NaN, which no standard JSON parser accepts, so
                # a report carrying one cannot be read by the automated caller the
                # whole --json contract exists for.
                metrics={
                    k: float(v) for k, v in model.test_metrics.items()
                    if k in REPORTED_METRICS and isinstance(v, (int, float))
                    and not isinstance(v, bool) and math.isfinite(float(v))
                },
            )
        )
        log.info(
            "%s seed %d: %s = %.4f on %d published test rows",
            endpoint.key, seed, endpoint.metric, score, model.provenance["n_test"],
        )

    result = OfficialResult(
        key=endpoint.key, metric=endpoint.metric, runs=runs, failures=failures, tuned=tune,
        n_seeds_requested=len(seeds), protocol_seeds=protocol_seeds,
    )
    log.info("%s", result.describe())
    return result


__all__ = ["OfficialResult", "SeedRun", "run_endpoint"]
