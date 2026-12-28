"""Count test rows also represented in training. Never use labels or predictions."""

from __future__ import annotations

import json
from pathlib import Path

from admetus.chem.featurizer import featurize_many
from admetus.data import loader, registry, splits


def overlap(key: str, directory: Path, seed: int = 0) -> dict:
    endpoint = registry.get_endpoint(key)
    dataset = loader.load(endpoint, directory)
    features = featurize_many(dataset.smiles, endpoint.featurizer_spec())
    split = splits.random_holdout(features.n_ok, seed=seed)
    matrix = features.matrix

    def bits(i):
        return matrix.indices[matrix.indptr[i]:matrix.indptr[i + 1]].tobytes()

    smiles = {features.canonical[i] for i in split.train}
    vectors = {bits(i) for i in split.train}
    return {
        "endpoint": key, "seed": seed, "n_test": len(split.test),
        "canonical_overlap": sum(features.canonical[i] in smiles for i in split.test),
        "feature_overlap": sum(bits(i) in vectors for i in split.test),
        "n_failed": len(features.failures),
    }


if __name__ == "__main__":
    for key in ("clearance_hepatocyte", "bbb", "caco2"):
        print(json.dumps(overlap(key, Path("data/raw"))), flush=True)
