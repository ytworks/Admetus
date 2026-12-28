"""Paired experiments on official splits. No production bundles are created.

Each arm changes a single choice in the reference pipeline. Reuse the sparse
features and the published test rows across arms and seeds. Tuning studies are
in-memory and private to a fold, so no previous trial influences a comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from admetus.chem.featurizer import featurize_many
from admetus.data import splits
from admetus.data.benchmark import OFFICIAL_SEEDS, OfficialSplit
from admetus.data.registry import Endpoint
from admetus.errors import InputDataError
from admetus.train import metrics, transforms, tuning

PK = frozenset(("vdss", "half_life", "clearance_hepatocyte", "clearance_microsome"))
BUDGET = 60
MIN_WINS = 4
FOLDS = 3


@dataclass(frozen=True)
class TrainingRows:
    """A selection from the training matrix, with possibly aggregated labels."""

    indices: np.ndarray
    labels: np.ndarray
    merged_rows: int = 0
    conflicting_rows_removed: int = 0


@dataclass(frozen=True)
class Prepared:
    train: sparse.csr_matrix
    test: sparse.csr_matrix
    y_test: np.ndarray
    test_positions: np.ndarray
    arms: dict[str, TrainingRows]


def collapse(canonical: list[str], labels: np.ndarray, classification: bool) -> TrainingRows:
    """Keep the first representative of each group, preserving publication order."""
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(canonical):
        groups.setdefault(name, []).append(i)
    selected, aggregated = [], []
    conflicts = 0
    for rows in groups.values():
        values = labels[rows]
        if classification and np.any(values != values[0]):
            conflicts += len(rows)
            continue
        selected.append(rows[0])
        aggregated.append(float(np.median(values)))
    return TrainingRows(
        np.asarray(selected, dtype=np.int64), np.asarray(aggregated),
        merged_rows=len(labels) - len(selected) - conflicts,
        conflicting_rows_removed=conflicts,
    )


def prepare(endpoint: Endpoint, split: OfficialSplit) -> Prepared:
    """Freeze the official test partition before considering any aggregation."""
    features = featurize_many(split.dataset.smiles, endpoint.featurizer_spec())
    kept_test = split.holdout[features.positions]
    y = split.dataset.y[features.positions]
    train = TrainingRows(np.arange((~kept_test).sum()), y[~kept_test])
    arms = {"reference": train}
    if endpoint.key in PK:
        arms["log10_safe"] = train
    if endpoint.is_classification:
        arms["binary_logloss"] = train

    # PPBR has no species column on this split. Pooling would combine species.
    canonical = [features.canonical[i] for i in np.flatnonzero(~kept_test)]
    if endpoint.key != "ppbr" and len(set(canonical)) < len(canonical):
        arms["deduplicate"] = collapse(canonical, train.labels, endpoint.is_classification)

    return Prepared(
        features.matrix[~kept_test], features.matrix[kept_test],
        y[kept_test], features.positions[kept_test], arms,
    )


def run_seed(endpoint: Endpoint, data: Prepared, arm: str, seed: int) -> dict[str, Any]:
    """Tune on train_val alone. Invert each fitted prediction before averaging."""
    rows = data.arms[arm]
    order = np.random.default_rng(seed).permutation(len(rows.indices))
    x, y = data.train[rows.indices[order]], rows.labels[order]
    params = tuning.fixed_params(endpoint.task, endpoint.metric, num_threads=1, seed=seed)
    if arm == "binary_logloss":
        params["metric"] = arm
    predictions, folds = [], []
    for i, fold in enumerate(splits.cv_folds(len(y), FOLDS)):
        transform = transforms.fit("log10_safe" if arm == "log10_safe" else None, y[fold.train])
        fit = tuning.tune_fold(
            x[fold.train], transform.forward(y[fold.train]), x[fold.test], transform.forward(y[fold.test]),
            params, seed=seed, time_budget=BUDGET,
            study_name=f"comparison-{endpoint.key}-{arm}-{seed}-{i}",
        )
        if not fit.boosters:
            raise InputDataError(f"{endpoint.key} {arm} seed {seed} fold {i} has no trained model")
        booster = fit.boosters[0]
        rounds = int(booster.best_iteration or booster.num_trees())
        predictions.append(transform.inverse(booster.predict(data.test, num_iteration=rounds, num_threads=1)))
        folds.append({
            "rounds": rounds, "trials": fit.n_trials, "tuner_failed": fit.tuner_failed,
            "transform": transform.to_dict(),
        })
    pred = np.mean(predictions, axis=0)
    names = ("auroc", "auprc") if endpoint.is_classification else ("spearman", "mae", "rmse")
    scores = {name: metrics.compute(name, data.y_test, pred) for name in names}
    if not np.isfinite(pred).all() or not np.isfinite(scores[endpoint.metric]):
        raise InputDataError(f"{endpoint.key} {arm} seed {seed}: non-finite prediction or primary score")
    return {
        "seed": seed, "n_train": len(y), "n_test": len(pred),
        "merged_rows": rows.merged_rows, "conflicting_rows_removed": rows.conflicting_rows_removed,
        "scores": {k: v if np.isfinite(v) else None for k, v in scores.items()},
        "folds": folds, "min": float(pred.min()), "max": float(pred.max()),
        "negative": int(np.count_nonzero(pred < 0)) if endpoint.key in PK else None,
        "outside_percent": int(np.count_nonzero((pred < 0) | (pred > 100))) if endpoint.key == "ppbr" else None,
    }


def summarize(endpoint: Endpoint, runs: dict[str, list[dict]], n_test_published: int) -> dict:
    """Compare completed pairs using raw scores. Also show TDC's rounded aggregates."""
    output = {}
    reference = {r["seed"]: r["scores"][endpoint.metric] for r in runs["reference"]}
    for name, records in runs.items():
        seeds = [r["seed"] for r in records]
        if seeds != list(OFFICIAL_SEEDS):
            raise ValueError("each arm requires the five official seeds in order")
        scores = np.asarray([r["scores"][endpoint.metric] for r in records])
        rounded = np.round(scores, 3)
        status = {
            "mean": float(np.round(rounded.mean(), 3)), "sd": float(np.round(rounded.std(), 3)),
            "mean_unrounded": float(scores.mean()), "sd_unrounded": float(scores.std()),
            "scored_all_rows": all(r["n_test"] == n_test_published for r in records),
            "runs": records,
        }
        if name != "reference":
            deltas = scores - np.asarray([reference[seed] for seed in seeds])
            signed = deltas if endpoint.higher_is_better else -deltas
            wins = int(np.count_nonzero(signed > 0))
            physical = endpoint.key not in PK or all(r["negative"] == 0 for r in records)
            eligible = status["scored_all_rows"] and output["reference"]["scored_all_rows"]
            status.update({
                "deltas": deltas.tolist(), "mean_delta": float(deltas.mean()), "wins": wins,
                "recommend": bool(eligible and signed.mean() > 0 and wins >= MIN_WINS and physical),
            })
        output[name] = status
    return output
