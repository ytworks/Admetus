"""Assemble raw validation predictions in training-row order for diagnostics.

Each fold has already used its validation rows to tune and stop. Pooling preserves
the predictor's output exactly. The labels are used only to compute metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from admetus.train import metrics as metrics_mod
from admetus.train.cv import FoldFit

POOLED_OOF_METHOD = "raw"


@dataclass(frozen=True)
class PooledOutOfFold:
    """Out-of-fold predictions assembled across folds.

    Attributes:
        prediction: One prediction per training row.
        covered: Rows that some fold held out for validation.
        per_fold: Each fold's own metric, kept as a diagnostic only.
    """

    prediction: np.ndarray
    covered: np.ndarray
    per_fold: list[float]

    @property
    def n_covered(self) -> int:
        return int(np.count_nonzero(self.covered))


def pool(fits: list[FoldFit], n_rows: int, task: str, metric: str, y: np.ndarray) -> PooledOutOfFold:
    """Assemble out-of-fold predictions from fitted folds.

    Args:
        fits: One entry per fold.
        n_rows: Size of the training set the folds index into.
        task: ``classification`` or ``regression``.
        metric: The endpoint's metric, for the per-fold diagnostics.
        y: Labels in the fitted space.

    Returns:
        The pooled predictions.
    """
    prediction = np.full(n_rows, np.nan, dtype=np.float64)
    covered = np.zeros(n_rows, dtype=bool)
    per_fold: list[float] = []

    for fit in fits:
        prediction[fit.valid_rows] = fit.valid_pred
        covered[fit.valid_rows] = True
        try:
            per_fold.append(metrics_mod.compute(metric, y[fit.valid_rows], fit.valid_pred))
        except (ValueError, IndexError):  # pragma: no cover - degenerate fold
            per_fold.append(float("nan"))

    return PooledOutOfFold(prediction=prediction, covered=covered, per_fold=per_fold)


def score(pooled: PooledOutOfFold, y: np.ndarray, metric: str) -> float:
    """Score the pooled predictions, over the covered rows only."""
    mask = pooled.covered & np.isfinite(pooled.prediction)
    if not np.any(mask):
        return float("-inf")
    try:
        value = metrics_mod.compute(metric, y[mask], pooled.prediction[mask])
    except ValueError:  # pragma: no cover - single-class pool
        return float("-inf")
    if not np.isfinite(value):
        return float("-inf")
    return float(value)


def as_objective(value: float, metric: str) -> float:
    """Turn a metric into something Optuna maximizes.

    Error metrics are negated rather than minimized, so every study in the
    project has the same direction and the logs read consistently.
    """
    if value == float("-inf"):
        return float("-inf")
    return value if metrics_mod.HIGHER_IS_BETTER[metric] else -value


def fold_diagnostics(pooled: PooledOutOfFold) -> dict[str, float]:
    """Summarize the per-fold metrics, as a diagnostic and never as the headline."""
    values = np.asarray([v for v in pooled.per_fold if np.isfinite(v)], dtype=float)
    if values.size == 0:
        return {"fold_mean": float("nan"), "fold_sd": float("nan"), "n_folds": 0}
    return {
        "fold_mean": float(values.mean()),
        "fold_sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "n_folds": int(values.size),
    }


__all__ = ["POOLED_OOF_METHOD", "PooledOutOfFold", "as_objective", "fold_diagnostics", "pool", "score"]
