"""Guard the separation of experiments, folds and published test rows."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from admetus.data.benchmark import OFFICIAL_SEEDS, OfficialSplit
from admetus.data.loader import Dataset
from admetus.data.registry import get_endpoint
from admetus.train import comparison as experiment


def test_grouping_merges_agreeing_rows_and_discards_only_classification_conflicts():
    canonical = ["C", "CO", "C", "O", "CO"]
    y = np.array([0, 1, 1, 0, 1], float)
    binary = experiment.collapse(canonical, y, True)
    assert binary.indices.tolist() == [1, 3]
    assert binary.labels.tolist() == [1, 0]
    assert binary.conflicting_rows_removed == 2 and binary.merged_rows == 1
    regression = experiment.collapse(canonical, y, False)
    assert regression.labels.tolist() == [0.5, 1, 0]
    assert regression.conflicting_rows_removed == 0 and regression.merged_rows == 2


@pytest.mark.parametrize("key", ["vdss", "ppbr"])
def test_published_test_duplicates_stay_in_place_and_do_not_affect_training(key):
    endpoint = get_endpoint(key)
    dataset = Dataset(key, list("abcd"), ["CCO", "OCC", "C(C)O", "C"], np.array([2, 4, 70, 80]), endpoint.task)
    split = OfficialSplit(key, dataset, np.array([False, False, True, True]), 2, 2)
    data = experiment.prepare(endpoint, split)
    assert data.y_test.tolist() == [70, 80]
    assert data.test_positions.tolist() == [2, 3]
    assert data.arms["reference"].labels.tolist() == [2, 4]
    if key == "ppbr":
        assert list(data.arms) == ["reference"]
    else:
        assert data.arms["deduplicate"].labels.tolist() == [3]
        assert data.arms["log10_safe"] is data.arms["reference"]


def test_log_floor_uses_only_fold_training_rows_and_inverse_precedes_averaging(monkeypatch):
    n = 60
    values = np.arange(1, n + 1, dtype=float)
    train = sparse.csr_matrix(values[:, None])
    rows = experiment.TrainingRows(np.arange(n), values)
    data = experiment.Prepared(
        train, train[:2], np.array([0.0001, 2.0]), np.arange(2), {"log10_safe": rows}
    )
    seen = []

    def tune(x, y, x_valid, y_valid, params, **kwargs):
        ids = x.toarray().ravel()
        seen.append((ids.min(), kwargs["study_name"]))
        assert params["metric"] == "rmse"
        assert np.allclose(y, np.log10(ids))
        assert not set(ids).intersection(x_valid.toarray().ravel())
        exponent = len(seen) - 1
        booster = SimpleNamespace(
            best_iteration=2, predict=lambda *a, **kw: np.array([exponent, exponent + 1])
        )
        return SimpleNamespace(boosters=[booster], n_trials=1, tuner_failed=False)

    monkeypatch.setattr(experiment.tuning, "tune_fold", tune)
    result = experiment.run_seed(get_endpoint("vdss"), data, "log10_safe", 1)
    assert len({name for _, name in seen}) == 3
    assert [f["transform"]["floor"] for f in result["folds"]] == [v / 2 for v, _ in seen]
    assert result["min"] == pytest.approx((1 + 10 + 100) / 3)
    assert result["negative"] == 0


def test_classification_experiment_changes_only_the_training_metric(monkeypatch):
    x = sparse.eye(60, format="csr")
    rows = experiment.TrainingRows(np.arange(60), np.arange(60) % 2)
    data = experiment.Prepared(
        x, x[:2], np.array([0, 1]), np.arange(2), {"reference": rows, "binary_logloss": rows}
    )
    calls = []

    def tune(x, y, x_valid, y_valid, params, **kwargs):
        calls.append((x.indices.tolist(), y.tolist(), params))
        booster = SimpleNamespace(best_iteration=1, predict=lambda *a, **kw: np.array([0.2, 0.8]))
        return SimpleNamespace(boosters=[booster], n_trials=1, tuner_failed=False)

    monkeypatch.setattr(experiment.tuning, "tune_fold", tune)
    for arm in data.arms:
        result = experiment.run_seed(get_endpoint("dili"), data, arm, 1)
        assert result["scores"] == {"auroc": 1, "auprc": 1}
    for (x, y, a), (xx, yy, b) in zip(calls[:3], calls[3:], strict=True):
        assert (x, y) == (xx, yy)
        assert a["metric"] == "binary_error"
        assert {**a, "metric": "binary_logloss"} == b


def test_decision_requires_five_complete_seeds_and_four_wins_in_the_metric_direction():
    def records(scores):
        return [
            {"seed": i, "n_test": 3, "scores": {"mae": v}}
            for i, v in zip(OFFICIAL_SEEDS, scores, strict=True)
        ]

    runs = {"reference": records([5] * 5), "deduplicate": records([4, 4, 4, 4, 6])}
    endpoint = get_endpoint("caco2")
    assert experiment.summarize(endpoint, runs, 3)["deduplicate"]["recommend"]
    assert not experiment.summarize(endpoint, runs, 4)["deduplicate"]["recommend"]
    runs["deduplicate"] = records([1, 1, 1, 6, 6])
    assert not experiment.summarize(endpoint, runs, 3)["deduplicate"]["recommend"]
    runs["deduplicate"].pop()
    with pytest.raises(ValueError, match="five"):
        experiment.summarize(endpoint, runs, 3)


@pytest.fixture
def driver():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[2] / "scripts" / "compare_training.py"
    module_spec = importlib.util.spec_from_file_location("compare_training", script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_pk_candidate_must_eliminate_negative_predictions_on_every_seed():
    def records(value):
        return [
            {"seed": seed, "n_test": 3, "scores": {"spearman": value}, "negative": 0}
            for seed in OFFICIAL_SEEDS
        ]

    runs = {"reference": records(0.5), "log10_safe": records(0.6)}
    endpoint = get_endpoint("vdss")
    assert experiment.summarize(endpoint, runs, 3)["log10_safe"]["recommend"]
    runs["log10_safe"][-1]["negative"] = 1
    assert not experiment.summarize(endpoint, runs, 3)["log10_safe"]["recommend"]


def test_ppbr_reference_counts_both_sides_of_percentage_range(monkeypatch):
    x = sparse.eye(60, format="csr")
    rows = experiment.TrainingRows(np.arange(60), np.ones(60))
    data = experiment.Prepared(
        x, x[:4], np.array([1, 10, 80, 91]), np.arange(4), {"reference": rows}
    )

    def tune(*args, **kwargs):
        booster = SimpleNamespace(best_iteration=1, predict=lambda *a, **kw: np.array([-1, 0, 100, 101]))
        return SimpleNamespace(boosters=[booster], n_trials=1, tuner_failed=False)

    monkeypatch.setattr(experiment.tuning, "tune_fold", tune)
    result = experiment.run_seed(get_endpoint("ppbr"), data, "reference", 1)
    assert result["outside_percent"] == 2
    assert result["scores"]["mae"] == 10.5


def test_resume_requires_matching_manifests_arm_and_seed(driver, tmp_path):
    path = tmp_path / "dili" / "reference" / "seed-1.json"
    config = tmp_path / "settings.json"
    driver.write_json(path, {"run_id": "first", "arm": "reference", "seed": 1})
    with pytest.raises(ValueError, match="missing"):
        driver.check_or_create(config, {"budget": 30})
    assert driver.read_checkpoint(path, "first", "reference", 1) == {"seed": 1}
    for request in [("changed", "reference", 1), ("first", "binary_logloss", 1), ("first", "reference", 2)]:
        with pytest.raises(ValueError, match="does not match"):
            driver.read_checkpoint(path, *request)


def test_untuned_fallback_prevents_recommendation(driver):
    def runs(score):
        return [
            {"seed": seed, "n_test": 50, "scores": {"auroc": score},
             "folds": [{"tuner_failed": False, "trials": 10}], "negative": None, "outside_percent": None}
            for seed in OFFICIAL_SEEDS
        ]

    records = {"reference": runs(0.7), "binary_logloss": runs(0.75)}
    records["reference"][0]["folds"] = [{"tuner_failed": True, "trials": 0}]
    result = driver.summarize_trials(get_endpoint("dili"), records, 50)
    assert result["reference"]["rebuilds"] == 1
    assert not result["binary_logloss"]["recommend"]
    table = driver.table([{"endpoint": "dili", "metric": "auroc", "n_test_published": 50, "arms": result}])
    assert "binary_logloss" in table and "+0.05000" in table


def test_render_includes_secondary_scores_and_removed_rows_without_training(driver, tmp_path, monkeypatch, capsys):
    def runs(score, merged, conflicts):
        return [
            {"seed": seed, "n_test": 50, "n_train": 100 - merged - conflicts,
             "merged_rows": merged, "conflicting_rows_removed": conflicts,
             "scores": {"auroc": score, "auprc": score - 0.1}, "folds": [],
             "negative": None, "outside_percent": None}
            for seed in OFFICIAL_SEEDS
        ]

    records = {"reference": runs(0.7, 0, 0), "binary_logloss": runs(0.8, 0, 0), "deduplicate": runs(0.65, 3, 4)}
    arms = driver.summarize_trials(get_endpoint("bbb"), records, 50)
    row = {"endpoint": "bbb", "metric": "auroc", "n_test_published": 50, "arms": arms}
    path = tmp_path / "report.json"
    driver.write_json(path, {"complete": True, "failed": {}, "results": [row]})
    monkeypatch.setattr(driver.sys, "argv", ["compare_training.py", "--render", str(path)])
    assert driver.main() == 0
    text = capsys.readouterr().out
    assert "bbb | binary_logloss | auprc | 0.60000 | 0.70000 | +0.10000" in text
    assert "bbb | 100 | 3 | 4 | 93" in text
