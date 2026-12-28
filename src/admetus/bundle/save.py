"""Writing a trained model to disk.

Boosters are stored as LightGBM's own text format, not pickled. A pickled
``Booster`` carries the object graph of the library version that made it, and
loading it under a different LightGBM is unreliable; the text format is the
documented interchange format and stays readable.

The metadata in ``bundle.json`` records the feature space, fold settings,
evaluation, and provenance. The retained columns live in ``columns.npz``.
Loading checks their digest before using a booster.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from admetus.bundle._replace import replace_bundle, stage_bundle
from admetus.chem.featurizer import golden_fingerprint
from admetus.errors import ModelError
from admetus.train.trainer import TrainedModel
from admetus.version import SCHEMA_VERSION, get_version

BUNDLE_FILE = "bundle.json"
COLUMNS_FILE = "columns.npz"
BOOSTER_PATTERN = "fold_{index}.txt"


def _library_versions() -> dict[str, str]:
    """Record the versions that produced the model."""
    import lightgbm
    import rdkit
    import scipy
    import sklearn

    return {
        "admetus": get_version(),
        "rdkit": rdkit.__version__,
        "lightgbm": lightgbm.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
    }


def save(model: TrainedModel, directory: Path) -> Path:
    """Write a trained model to ``directory/<endpoint key>``.

    Finish the new copy before moving the old directory aside for replacement.

    Returns:
        The bundle directory.
    """
    from admetus.bundle.load import verify

    target = Path(directory) / model.endpoint.key
    try:
        with stage_bundle(target, ".partial") as staging:
            _write_bundle(model, staging)
            ok, problems = verify(staging)
            if not ok:
                raise ModelError(f"refusing to save {target.name}: " + "; ".join(problems))
            replace_bundle(staging, target)
    except OSError as exc:
        raise ModelError(f"could not save bundle at {target}: {exc}") from exc
    return target


def _write_bundle(model: TrainedModel, staging: Path) -> None:
    """Write the ensemble, basis and record into the staging directory."""
    for index, (booster, rounds) in enumerate(zip(model.boosters, model.fold_rounds, strict=True)):
        booster.save_model(str(staging / BOOSTER_PATTERN.format(index=index)), num_iteration=rounds)

    np.savez_compressed(staging / COLUMNS_FILE, kept_indices=model.basis.kept.astype(np.int32))

    endpoint = model.endpoint
    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "endpoint": {
            "key": endpoint.key,
            "dataset": endpoint.tdc_name,
            "label_name": endpoint.label_name,
            "task": endpoint.task,
            "metric": endpoint.metric,
            "unit": endpoint.unit,
            "output_range": list(endpoint.output_range) if endpoint.output_range else None,
            "in_official_group": endpoint.in_official_group,
            "correlated_with": list(endpoint.correlated_with),
            "description": endpoint.description,
        },
        "featurizer": {
            "spec": model.spec.to_dict(),
            "spec_sha256": model.spec.spec_sha256,
            "column_sha256": model.spec.column_sha256(model.basis.kept),
            "n_raw_features": model.spec.n_features,
            "n_features": model.basis.n_cols,
            "golden_fingerprint": golden_fingerprint(model.spec),
        },
        "model": {
            "n_boosters": model.n_boosters,
            "num_boost_rounds": list(model.fold_rounds),
            # Keep both legacy summaries readable. Each fold has its own stopping
            # point and, when tuned, its own params in cross_validation.per_fold.
            "num_boost_round": model.rounds,
            "num_boost_round_aggregation": "max",
            "params_fold": 0,
            "params": {k: v for k, v in model.params.items() if k != "num_threads"},
        },
        "transform": model.transform.to_dict(),
        "metrics": model.test_metrics,
        "cross_validation": model.cv_record,
        "provenance": model.provenance,
        "libraries": _library_versions(),
    }
    (staging / BUNDLE_FILE).write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )


__all__ = [
    "BOOSTER_PATTERN",
    "BUNDLE_FILE",
    "COLUMNS_FILE",
    "golden_fingerprint",
    "save",
]
