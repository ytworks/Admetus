"""Resume the same fold only while its actual training inputs agree."""

from unittest.mock import Mock

import numpy as np

from admetus.bundle import load, save
from admetus.data.loader import Dataset
from admetus.data.registry import get_endpoint
from admetus.train import trainer, tuning


def test_study_names_follow_training_rows_and_each_fold_saves_its_own_booster(monkeypatch, tmp_path):
    endpoint = get_endpoint("caco2")
    # Row 0 drops out during featurization. The published training rows are
    # 1..60 inclusive, followed by ten held-out rows.
    smiles = ["not_a_molecule"] + ["CC", "CCO"] * 35
    holdout = np.arange(len(smiles)) > 60
    names = []
    rounds = (2, 7, 4)

    def tune(*args, study_name, **kwargs):
        index = len(names) % len(rounds)
        names.append(study_name)
        booster = Mock(best_iteration=rounds[index])
        booster.predict.side_effect = lambda x, **kwargs: np.arange(x.shape[0], dtype=float)
        return tuning.TuneResult(
            params={"num_leaves": 3 + index}, score=0.5, n_trials=1, seed=0, time_budget=1, boosters=[booster]
        )

    monkeypatch.setattr(tuning, "tune_fold", tune)

    def train(rows):
        dataset = Dataset(
            key=endpoint.key,
            ids=[str(i) for i in range(len(rows))],
            smiles=rows,
            y=np.array([float(len(s)) for s in rows]),
            task=endpoint.task,
        )
        return trainer.train_endpoint(endpoint, dataset, holdout=holdout, bootstrap_resamples=0)

    model = train(smiles)
    assert len(set(names)) == 3
    train([*smiles[:-1], "COC"])
    assert names[:3] == names[3:6]
    train([*smiles[:60], "COC", *smiles[61:]])
    assert set(names[:3]).isdisjoint(names[6:])

    # Inspect the staging record. This test uses fake boosters, which must
    # never pass the public save() verifier.
    save._write_bundle(model, tmp_path)
    record = load.read_metadata(tmp_path)
    assert record["model"]["num_boost_rounds"] == list(rounds)
    assert record["model"]["params"] == {"num_leaves": 3}
    per_fold = record["cross_validation"]["per_fold"]
    assert [fold["best_params"]["num_leaves"] for fold in per_fold] == [3, 4, 5]
    for index, booster in enumerate(model.boosters):
        # One validation prediction and one held-out prediction only.
        assert booster.predict.call_count == 2
        assert booster.save_model.call_args.kwargs["num_iteration"] == rounds[index]
        assert per_fold[index]["best_iteration"] == rounds[index]
