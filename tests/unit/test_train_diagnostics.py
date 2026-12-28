"""Raw out-of-fold predictions and bootstrap intervals on degenerate resamples."""

import numpy as np
import pytest

from admetus.train import metrics, objectives
from admetus.train.cv import FoldFit


def test_pool_preserves_predictions_when_fold_labels_shift():
    fits = [
        FoldFit(None, np.array([1.0, 2.0]), np.array([3, 1]), 1, True),
        FoldFit(None, np.array([4.0, 5.0]), np.array([0, 2]), 1, True),
    ]
    expected = np.array([4.0, 2.0, 5.0, 1.0])
    shifted = expected + np.array([0.0, 10.0, 0.0, 10.0])
    for labels, mae in [(expected, 0.0), (shifted, 5.0)]:
        pooled = objectives.pool(fits, len(labels), "regression", "mae", labels)
        np.testing.assert_array_equal(pooled.prediction, expected)
        assert pooled.n_covered == 4
        assert objectives.score(pooled, labels, "mae") == mae


def test_spearman_ignores_constant_resamples():
    y = np.array([1.0] * 9 + [2.0])
    interval = metrics.bootstrap("spearman", y, y, n_resamples=200, seed=0)
    assert (interval.value, interval.low, interval.high) == pytest.approx((1.0, 1.0, 1.0))


def test_brier_includes_single_class_resamples():
    interval = metrics.bootstrap("brier", np.zeros(5), np.full(5, 0.5), n_resamples=50)
    assert (interval.value, interval.low, interval.high) == (0.25, 0.25, 0.25)


@pytest.mark.parametrize("metric", ["auroc", "auprc"])
def test_rank_metrics_still_skip_single_class_resamples(metric):
    y = np.array([0.0, 1.0])
    interval = metrics.bootstrap(metric, y, y, n_resamples=50)
    assert (interval.low, interval.high) == (1.0, 1.0)


@pytest.mark.parametrize("resamples", [0, 50])
def test_no_finite_resamples_leaves_the_interval_undefined(resamples):
    interval = metrics.bootstrap("spearman", np.arange(5), np.ones(5), n_resamples=resamples)
    assert np.isnan(interval.low) and np.isnan(interval.high)
