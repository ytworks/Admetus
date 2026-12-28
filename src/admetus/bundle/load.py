"""Reading a trained model back, and refusing one that does not match.

A model is only meaningful against the column space it was trained on, so loading
verifies three things before anything is predicted:

* the featurizer spec in the bundle matches a spec this install can build;
* the retained columns hash to what the bundle recorded;
* the three golden molecules fingerprint to the recorded digest, which catches an
  RDKit change that moved bit positions.

The first two are hard failures. The RDKit version alone is only a warning, since
a version bump that leaves the fingerprints identical is harmless and the golden
digest is the real test.
"""

from __future__ import annotations

import json
import sys
import zipfile
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from admetus._compat import load_lightgbm
from admetus.bundle.save import (
    BOOSTER_PATTERN,
    BUNDLE_FILE,
    COLUMNS_FILE,
    golden_fingerprint,
)
from admetus.chem.spec import FeaturizerSpec
from admetus.errors import ModelError, SpecMismatchError
from admetus.logging import get_logger
from admetus.train import transforms
from admetus.train.prune import ColumnBasis

log = get_logger("bundle.load")


@dataclass
class LoadedModel:
    """A model ready to predict.

    Attributes:
        key: Endpoint key, which is also the base output column name.
        task: ``classification`` or ``regression``.
        spec: The feature space to build.
        basis: The retained columns.
        boosters: The fold ensemble.
        transform: Label transform, for mapping output back to the published scale.
        unit: Unit of the published label.
        metadata: The whole bundle record.
    """

    key: str
    task: str
    spec: FeaturizerSpec
    basis: ColumnBasis
    boosters: list[Any]
    transform: transforms.Transform
    unit: str
    metadata: dict[str, Any]

    @property
    def is_classification(self) -> bool:
        return self.task == "classification"

    @property
    def n_boosters(self) -> int:
        """Taken from what was loaded, never from a stored count."""
        return len(self.boosters)


def read_metadata(directory: Path) -> dict[str, Any]:
    """Read a bundle's record without loading the models.

    Raises:
        ModelError: The bundle is missing or its record is unreadable.
    """
    path = Path(directory) / BUNDLE_FILE
    if not path.is_file():
        raise ModelError(
            f"no model bundle at {directory}. "
            f"Train one with 'admetus train --endpoint {Path(directory).name}'."
        )
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ModelError(f"{path} is not readable JSON: {exc}") from exc
    if not isinstance(meta, dict):
        raise ModelError(f"{path} must contain a JSON object")
    return meta


#: The last section a complete LightGBM text model carries. A file cut short keeps
#: valid-looking tree lines and loses this, which is the shape a partial copy or a
#: half-finished download has. Only the trailer is required: the marker that closes
#: the tree list sits before the feature-importance and parameter sections, which on
#: a wide model are themselves larger than any tail worth reading.
BOOSTER_TRAILER = "end of parameters"

#: How much of the end of a booster file to read when checking it is whole. The
#: trailer sits in the last few hundred bytes; reading the whole 37 MB of a large
#: model to find it would make verification cost more than loading it.
BOOSTER_TAIL_BYTES = 8192


def _booster_problem(path: Path) -> str | None:
    """Say why a booster file is not a whole model, or ``None`` when it looks whole."""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(64)
            handle.seek(max(0, size - BOOSTER_TAIL_BYTES))
            tail = handle.read()
    except OSError as exc:  # pragma: no cover - unreadable file
        return f"could not be read: {exc}"
    if not head.startswith(b"tree"):
        return "does not start like a LightGBM text model"
    text = tail.decode("utf-8", errors="replace")
    if BOOSTER_TRAILER not in text:
        return (
            "is cut short: a complete model ends with its parameter section, and this "
            "one does not. It would fail at the first prediction."
        )
    return None


#: How long the child process gets to load a bundle's boosters. The largest here is
#: 37 MB across five folds and loads in about a second.
LOAD_CHECK_TIMEOUT = 120.0


def _boosters_load(directory: Path) -> list[str]:
    """Load the boosters in a child process and return what went wrong, if anything.

    A non-zero exit with no readable answer is itself the answer: the loader died,
    which is what a native abort looks like from here.
    """
    import subprocess

    try:
        done = subprocess.run(
            [sys.executable, "-m", "admetus.bundle._loadcheck", str(directory)],
            capture_output=True, text=True, timeout=LOAD_CHECK_TIMEOUT, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        return [f"the boosters could not be checked: {exc}"]

    try:
        answer = json.loads(done.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        detail = (done.stderr or done.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else f"exit {done.returncode}"
        return [
            "LightGBM could not read the boosters: the loader exited with "
            f"{done.returncode} without reporting ({tail})"
        ]
    return [] if answer.get("ok") else list(answer.get("problems") or ["the boosters do not load"])


#: Record fields that name post-processing this install no longer performs. A bundle
#: carrying any of them was trained by a version that mapped its model's output
#: before reporting it, and serving it here would publish the wrong number in the
#: wrong unit -- a VDss bundle's log10 output read as L/kg, which is 0.26 reported as
#: -0.58. There is no migration: the mapping code is gone, so such a bundle is
#: refused and has to be retrained.
RETIRED_POST_PROCESSING = (
    ("transform", lambda v: bool(v) and v.get("name") not in (None, "identity")),
    ("calibrator", lambda v: v is not None),
    ("decision_threshold", lambda v: v is not None),
    ("interval", lambda v: v is not None),
    ("applicability_domain", lambda v: bool(v)),
)


def retired_post_processing(meta: dict[str, Any]) -> list[str]:
    """Name the post-processing steps a bundle records that this install cannot do."""
    found = []
    for field, is_set in RETIRED_POST_PROCESSING:
        value = meta.get(field)
        if field == "transform" and value is None:
            continue
        try:
            if is_set(value):
                found.append(field)
        except AttributeError:  # pragma: no cover - a record of another shape
            found.append(field)
    endpoint = meta.get("endpoint") or {}
    if isinstance(endpoint, dict) and endpoint.get("output_range"):
        found.append("endpoint.output_range")
    return found


def verify(
    directory: Path, check_fingerprint: bool = True, check_boosters: bool = True
) -> tuple[bool, list[str]]:
    """Check a bundle without loading it for prediction.

    Args:
        directory: The bundle.
        check_fingerprint: Fingerprint the golden molecules, which catches an RDKit
            change that moved bit positions.
        check_boosters: Check that every booster loads and serves the bundle's own
            column space. Counting the files is not enough, and neither is reading
            them: a structural check on the end of the file caught a model cut in
            half and accepted a real one missing its last two bytes, because the
            damage was in the trailing metadata LightGBM reads after the marker. So
            the boosters are loaded, in a child process -- LightGBM's parser aborts
            the process on some truncations, raising from C++ through a path Python
            cannot catch, and a verifier must not be the thing that kills the run.
            Their feature counts are compared with the retained basis too, because
            an intact booster from another feature preset loads perfectly and then
            predicts on the wrong width.

    Returns:
        ``(ok, problems)``.
    """
    directory = Path(directory)
    try:
        meta = read_metadata(directory)
    except ModelError as exc:
        return False, [str(exc)]
    _, problems = _check(directory, meta, check_fingerprint, check_boosters)
    return not problems, problems


def _read_basis(columns: Path, n_raw: int) -> ColumnBasis:
    """Read the NPZ and its lazy array before closing it, reporting corrupt inputs together."""
    try:
        with np.load(columns, allow_pickle=False) as archive:
            kept = archive["kept_indices"]
        if not isinstance(kept, np.ndarray) or kept.dtype.kind not in "iu":
            raise ValueError("kept_indices must be an integer array")
        if np.any(kept < 0) or np.any(kept >= n_raw):
            raise ValueError("kept_indices are outside the raw feature space")
        return ColumnBasis(kept=kept.astype(np.int32, copy=False), n_raw=n_raw)
    except (OSError, EOFError, ValueError, TypeError, KeyError, zipfile.BadZipFile, zlib.error) as exc:
        raise SpecMismatchError(f"{columns.name} cannot be read: {exc}") from exc


def _check(
    directory: Path, meta: dict[str, Any], check_fingerprint: bool, check_boosters: bool,
) -> tuple[ColumnBasis | None, list[str]]:
    """Keep the checked basis for prediction so a second read cannot change it."""
    problems: list[str] = []
    endpoint = meta.get("endpoint")
    if (
        not isinstance(endpoint, dict)
        or not isinstance(endpoint.get("key"), str)
        or not endpoint["key"]
        or endpoint.get("task") not in ("classification", "regression")
        or not isinstance(endpoint.get("metric"), str)
    ):
        problems.append("endpoint must record a key, task and metric")
    if meta.get("libraries") is not None and not isinstance(meta["libraries"], dict):
        problems.append("libraries must be a JSON object")
    retired = retired_post_processing(meta)
    if retired:
        problems.append(
            "this bundle records post-processing that this install no longer performs "
            f"({', '.join(retired)}). Serving it would report the model's own output as though "
            "it had been mapped back to the published scale, which is wrong by whatever the "
            "mapping did. Retrain the endpoint: 'admetus train --endpoint "
            f"{Path(directory).name} --force'."
        )

    featurizer = meta.get("featurizer") or {}
    try:
        spec = FeaturizerSpec.from_dict(featurizer["spec"])
    except (KeyError, TypeError, ValueError) as exc:
        return None, [*problems, f"featurizer spec is unusable: {exc}"]

    if spec.spec_sha256 != featurizer.get("spec_sha256"):
        problems.append("featurizer spec digest does not match the spec recorded beside it")

    columns = directory / COLUMNS_FILE
    basis = None
    if not columns.is_file():
        problems.append(f"{COLUMNS_FILE} is missing")
    else:
        try:
            basis = _read_basis(columns, spec.n_features)
        except SpecMismatchError as exc:
            problems.append(str(exc))
        else:
            if spec.column_sha256(basis.kept) != featurizer.get("column_sha256"):
                problems.append("retained columns do not match the digest recorded for them")
            if basis.n_cols != featurizer.get("n_features"):
                problems.append("retained column count disagrees with the bundle record")
            if basis.n_raw != featurizer.get("n_raw_features"):
                problems.append("raw column count disagrees with the featurizer spec")

    model = meta.get("model")
    if not isinstance(model, dict):
        return basis, [*problems, "the bundle's model must be a JSON object"]
    expected = model.get("n_boosters")
    if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1:
        return basis, [*problems, "model.n_boosters must be a positive integer"]
    for index in range(expected):
        path = directory / BOOSTER_PATTERN.format(index=index)
        if not path.is_file():
            problems.append(f"expected {expected} booster file(s), {path.name} is missing")
            break
        if check_boosters:
            problem = _booster_problem(path)
            if problem:
                problems.append(f"{path.name} {problem}")
    if check_boosters and not problems:
        problems.extend(_boosters_load(directory))

    if check_fingerprint:
        recorded = featurizer.get("golden_fingerprint")
        if not isinstance(recorded, str) or not recorded:
            problems.append("the bundle has no usable golden_fingerprint to verify")
        else:
            try:
                actual = golden_fingerprint(spec)
            except Exception as exc:  # pragma: no cover - RDKit failure
                problems.append(f"could not fingerprint the golden molecules: {exc}")
            else:
                if actual != recorded:
                    problems.append(
                        "the golden molecules now fingerprint differently "
                        f"({actual[:16]} vs {recorded[:16]}); this install would read different "
                        "features than the model was trained on"
                    )
    return basis, problems


@lru_cache(maxsize=64)
def load(directory: str, check_fingerprint: bool = True) -> LoadedModel:
    """Load one bundle for prediction.

    Cached per process: ``predict`` reads each bundle once and reuses it across
    every chunk rather than per chunk.

    Raises:
        ModelError: The bundle is missing or incomplete.
        SpecMismatchError: It does not match the feature space this install builds.
    """
    path = Path(directory)
    meta = read_metadata(path)

    # Skip the verification subprocess. We check each file's structure here and
    # let LightGBM parse it once. Only the subprocess can isolate a native abort.
    basis, problems = _check(path, meta, check_fingerprint, check_boosters=False)
    if problems or basis is None:
        raise SpecMismatchError(
            f"model bundle at {path} cannot be used here:\n  - " + "\n  - ".join(problems)
        )
    spec = FeaturizerSpec.from_dict(meta["featurizer"]["spec"])

    recorded_rdkit = (meta.get("libraries") or {}).get("rdkit")
    if recorded_rdkit:
        import rdkit

        if rdkit.__version__ != recorded_rdkit:
            log.warning(
                "%s was trained with RDKit %s, this install has %s. The golden fingerprint "
                "matches, so the feature space is unchanged.",
                meta["endpoint"]["key"], recorded_rdkit, rdkit.__version__,
            )

    lgb = load_lightgbm()
    n_boosters = meta["model"]["n_boosters"]
    boosters = []
    for index in range(n_boosters):
        filename = path / BOOSTER_PATTERN.format(index=index)
        problem = _booster_problem(filename)
        if problem:
            raise ModelError(f"{filename} {problem}")
        try:
            booster = lgb.Booster(model_file=str(filename))
            width = int(booster.num_feature())
        except (lgb.basic.LightGBMError, OSError, ValueError) as exc:
            # LightGBM reads trailing metadata as JSON, which can raise ValueError.
            raise ModelError(f"{filename} could not be loaded by LightGBM: {exc}") from exc
        if width != basis.n_cols:
            raise SpecMismatchError(f"{filename} expects {width} feature(s) but the bundle's basis has {basis.n_cols}")
        boosters.append(booster)

    endpoint = meta["endpoint"]
    return LoadedModel(
        key=endpoint["key"],
        task=endpoint["task"],
        spec=spec,
        basis=basis,
        boosters=boosters,
        transform=transforms.from_dict(meta.get("transform")),
        unit=endpoint.get("unit", ""),
        metadata=meta,
    )


def available(models_dir: Path) -> list[str]:
    """List endpoint keys with a bundle present, in alphabetical order."""
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    return sorted(p.name for p in models_dir.iterdir() if not p.name.startswith(".") and (p / BUNDLE_FILE).is_file())


__all__ = [
    "RETIRED_POST_PROCESSING",
    "LoadedModel",
    "available",
    "load",
    "read_metadata",
    "retired_post_processing",
    "verify",
]
