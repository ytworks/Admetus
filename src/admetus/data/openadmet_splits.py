"""The published OpenADMET challenge splits: the only ones a leaderboard scores.

Most of what this project trains on has no published partition, so its numbers come
from a random held-out set and can only be compared with themselves. The PXR blind
challenge is the exception: it published a fixed train/test split, unblinded the
test labels when it closed, and published a leaderboard of 100 entries ranked by MAE
with Spearman rho beside it. Training on that split and scoring that test set once
per seed is the same protocol :mod:`admetus.data.benchmark` runs for the TDC
benchmark group, and it is the one place a number from this project can be put next
to someone else's.

It is kept apart from :mod:`admetus.data.benchmark` rather than folded into it. That
module is gated on ``in_official_group`` and finds its split files by lowercasing
``tdc_name`` inside one downloaded archive; neither applies here, and bending it
until both did would make one module serve two protocols that happen to share a
shape.

Three things this deliberately does not do:

* It does not score the ``TEST_BLINDED`` file. That is the same 513 compounds with
  the labels removed, which is what entrants were given during the challenge.
* It does not use the ChEMBL PXR depositions as training data for a leaderboard
  number. That would measure the ChEMBL curation under the challenge's test set,
  which is a different claim; ``scripts/openadmet_pxr_overlap.py`` exists for the
  leakage question that comes with it.
* It does not invent a split for any other endpoint. Asked for one, it refuses.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from admetus.data.benchmark import OfficialSplit
from admetus.data.download import fetch
from admetus.data.loader import Dataset
from admetus.data.registry import OPENADMET, Endpoint
from admetus.errors import InputDataError, UsageError
from admetus.logging import get_logger

log = get_logger("data.openadmet_splits")

#: The dataset repository and the revision these digests belong to. A HuggingFace
#: resolve URL pinned to a commit is immutable; ``main`` is not, and the dataset's
#: own changelog records a SMILES correction, so a copy fetched from ``main`` before
#: that date is a different dataset wearing the same name.
PXR_REPO = "openadmet/pxr-challenge-train-test"
PXR_REVISION = "063e723841063c2dfa86231f58fb59a6a738d113"
PXR_BASE = f"https://huggingface.co/datasets/{PXR_REPO}/resolve/{PXR_REVISION}"

#: The challenge's own column names.
SMILES_COLUMN = "SMILES"
LABEL_COLUMN = "pEC50"
ID_COLUMN = "Molecule Name"

#: The protocol's seeds, matching the TDC one so the two tables read alike.
CHALLENGE_SEEDS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class ChallengeFile:
    """One published file of a challenge split."""

    name: str
    sha256: str
    n_rows: int

    @property
    def url(self) -> str:
        return f"{PXR_BASE}/{self.name}"


@dataclass(frozen=True)
class Challenge:
    """A published challenge split, and the endpoint it defines.

    The selector and the endpoint key differ on purpose: ``--endpoint pxr`` selects,
    and the result is recorded under ``pxr_challenge`` so it cannot be confused with
    the registered ``pxr_*`` depositions. A report therefore carries both -- the
    runner writes the selector into each row -- so nothing has to map one back to
    the other.

    The endpoint is built here rather than looked up, because the challenge is not
    one of the registered depositions: it is a separate measurement by a separate
    assay, and giving it a registry entry would put a dataset in the registry that
    ``admetus openadmet train`` cannot train from the catalogs.
    """

    key: str
    train: ChallengeFile
    #: Files that were released to entrants before the final phase and so belong on
    #: the training side, not the scored side.
    train_extra: tuple[ChallengeFile, ...]
    #: The set the published final standings are computed over. Only this is scored.
    scored: tuple[ChallengeFile, ...]
    unit: str
    target: str
    description: str
    leaderboard: str
    #: The leaderboard's own primary metric, and how its +/- was obtained. Both are
    #: recorded so a table putting the two side by side can say precisely how they
    #: differ rather than implying they do not.
    leaderboard_metric: str
    leaderboard_spread: str
    #: Why a result from this project cannot be placed beside the published entries
    #: as an equal. Empty would mean the protocols match; they do not.
    not_comparable_because: tuple[str, ...]

    @property
    def n_test(self) -> int:
        return sum(f.n_rows for f in self.scored)

    @property
    def n_train_published(self) -> int:
        return self.train.n_rows + sum(f.n_rows for f in self.train_extra)

    @property
    def files(self) -> tuple[ChallengeFile, ...]:
        return (self.train, *self.train_extra, *self.scored)

    def endpoint(self) -> Endpoint:
        """The endpoint this challenge scores, as the protocol needs it."""
        return Endpoint(
            key=self.key,
            tdc_name=self.key,
            source=OPENADMET,
            task="regression",
            metric="mae",
            unit=self.unit,
            target=self.target,
            endpoint_type="EC50",
            in_official_group=False,
            description=self.description,
        )


#: The challenges with a public split and a public leaderboard. One, today. An
#: endpoint not named here has no published partition, and asking for one is refused
#: rather than approximated -- the same rule `admetus benchmark` applies to the seven
#: TDC endpoints outside the official group.
CHALLENGES: dict[str, Challenge] = {
    "pxr": Challenge(
        key="pxr_challenge",
        train=ChallengeFile(
            "pxr-challenge_TRAIN.csv",
            "fdc2252bb5763ab5742e78cb1ba692bebe131a972cf83aa1bd45e43d8c5bc223",
            4139,
        ),
        # Analog Set 1: released to entrants at the end of phase 1, so they could
        # train on it through the final phase. Scoring it would be scoring rows the
        # leaderboard's entrants had the labels for.
        train_extra=(
            ChallengeFile(
                "pxr-challenge_TEST_PHASE_1_UNBLINDED.csv",
                "5428632361f598376fece2ebb3a8f247b71777b708bceb4254e36a2cb3430c75",
                253,
            ),
        ),
        # Analog Set 2. The organisers state the final activity standings are
        # "evaluated strictly on the hidden Analog Set 2", so this alone is the
        # comparable test set. Scoring all 513 -- as this project did at first --
        # mixes 253 rows the entrants could train on into the number, and is not
        # the quantity the leaderboard ranks.
        scored=(
            ChallengeFile(
                "pxr-challenge_TEST_PHASE_2_UNBLINDED.csv",
                "f875351862965f85bbf9aad38b3910a9506c40f293f4d7b90fd2562d55bd63ff",
                260,
            ),
        ),
        unit="pEC50 (-log10(molarity))",
        target="PXR",
        description="Pregnane X receptor induction, the OpenADMET PXR blind challenge.",
        leaderboard="https://doi.org/10.5281/zenodo.21786098",
        leaderboard_metric="RAE (relative absolute error) of the pEC50 predictions",
        leaderboard_spread=(
            "mean and standard deviation over 1000 bootstrap iterations, with replacement"
        ),
        # Read off the organisers' own description of the scoring, at
        # https://openadmet.ghost.io/predicting-pxr-induction-we-have-liftoff/ .
        # Each of these has to be closed before a number here may be set beside
        # theirs; the scoring code they point at
        # (github.com/OpenADMET/PXR-Challenge-Tutorial) is where to match them.
        not_comparable_because=(
            "the leaderboard ranks on RAE and this protocol reports MAE, which is a "
            "different quantity, not a rescaling of the same one",
            "the leaderboard's spread is the standard deviation over 1000 bootstrap "
            "iterations with replacement; this protocol reports a percentile interval "
            "over 2000 resamples, averaged across five seeds",
            "the leaderboard scores one submitted prediction set; this protocol "
            "retrains the model once per seed",
            "the organisers do not state what their bootstrap resamples, so even the "
            "resampling unit is unconfirmed",
        ),
    ),
}


def get_challenge(key: str) -> Challenge:
    """Look up a challenge, or refuse.

    Raises:
        UsageError: No published split for that endpoint. Refusing is the point: a
            score against a partition we invented is not comparable with anything,
            and would be read as though it were.
    """
    try:
        return CHALLENGES[key]
    except KeyError:
        raise UsageError(
            f"no published challenge split for {key!r}. The OpenADMET endpoints with "
            f"one are {sorted(CHALLENGES)}. Everything else is reported on the random "
            "held-out set by 'admetus openadmet evaluate'."
        ) from None


def fetch_challenge(key: str, directory: Path, overwrite: bool = False) -> list[Path]:
    """Download one challenge's files, verifying each against its pinned digest."""
    challenge = get_challenge(key)
    directory = Path(directory)
    paths = []
    for published in challenge.files:
        result = fetch(
            published.url,
            directory / published.name,
            overwrite=overwrite,
            expected_sha256=published.sha256,
        )
        paths.append(result.path)
        log.info(
            "%s %s (%d bytes)", "cached" if result.from_cache else "fetched",
            published.name, result.n_bytes,
        )
    return paths


def _read(path: Path, published: ChallengeFile) -> tuple[list[str], list[str], list[float]]:
    """One challenge CSV, as ids, SMILES and labels.

    An unreadable row is **refused**, not dropped. This is the one reader whose
    output is put beside a third party's leaderboard, and a score is only over the
    same compounds if every published row is there. Dropping silently would shrink
    the denominator the comparability check measures against, so the check would pass
    by construction -- and the published file is a moving target, since the dataset's
    own changelog already records one correction.

    :mod:`admetus.data.benchmark` refuses the same way for the TDC splits.
    """
    import csv

    if not path.is_file():
        raise InputDataError(
            f"missing {path}. Run 'admetus openadmet benchmark fetch' first."
        )
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise InputDataError(f"{path} has no rows")
    for column in (SMILES_COLUMN, LABEL_COLUMN):
        if column not in rows[0]:
            raise InputDataError(
                f"{path.name} has no {column!r} column; header is {list(rows[0])}"
            )

    ids, smiles, labels = [], [], []
    for number, row in enumerate(rows, start=2):
        text = (row.get(LABEL_COLUMN) or "").strip()
        structure = (row.get(SMILES_COLUMN) or "").strip()
        if not structure:
            raise InputDataError(f"{path.name} line {number}: no structure")
        try:
            value = float(text)
        except ValueError:
            raise InputDataError(
                f"{path.name} line {number}: {LABEL_COLUMN} {text!r} is not a number. "
                "This is a published split scored against a public leaderboard, so a "
                "row that cannot be read is refused rather than dropped: a score over "
                "fewer compounds is not a score over the published set."
            ) from None
        ids.append((row.get(ID_COLUMN) or f"row{number}").strip())
        smiles.append(structure)
        labels.append(value)

    if len(rows) != published.n_rows:
        raise InputDataError(
            f"{path.name} holds {len(rows)} row(s), the pinned split records "
            f"{published.n_rows}. The digest matched, so these are the bytes that were "
            "pinned and the recorded count is wrong; fix the count rather than scoring "
            "against a denominator nothing checked."
        )
    return ids, smiles, labels


def load_challenge_split(key: str, directory: Path) -> OfficialSplit:
    """Read a challenge's published partition into the shape the protocol takes.

    Train rows first, then test rows, with ``holdout`` true over the test block --
    the same arrangement :func:`admetus.data.benchmark.load_official_split` builds,
    so :func:`admetus.train.official.run_endpoint` drives both without knowing which
    protocol it is running.
    """
    challenge = get_challenge(key)
    directory = Path(directory)

    train_ids, train_smiles, train_y = _read(directory / challenge.train.name, challenge.train)
    for published in challenge.train_extra:
        ids, smiles, labels = _read(directory / published.name, published)
        train_ids += ids
        train_smiles += smiles
        train_y += labels

    test_ids: list[str] = []
    test_smiles: list[str] = []
    test_y: list[float] = []
    for published in challenge.scored:
        ids, smiles, labels = _read(directory / published.name, published)
        test_ids += ids
        test_smiles += smiles
        test_y += labels

    holdout = np.zeros(len(train_smiles) + len(test_smiles), dtype=bool)
    holdout[len(train_smiles):] = True

    provenance: dict[str, Any] = {
        "source": f"OpenADMET challenge split, {PXR_REPO} at {PXR_REVISION}",
        "train_files": [challenge.train.name] + [f.name for f in challenge.train_extra],
        "scored_files": [f.name for f in challenge.scored],
        "n_train": len(train_smiles),
        "n_test": len(test_smiles),
        "n_test_published": challenge.n_test,
        "leaderboard": challenge.leaderboard,
    }
    dataset = Dataset(
        key=challenge.key,
        ids=train_ids + test_ids,
        smiles=train_smiles + test_smiles,
        y=np.asarray(train_y + test_y, dtype=np.float64),
        task="regression",
        provenance=provenance,
    )
    # `n_test` is the pinned published count, not `len(test_smiles)`. It reaches
    # `SeedRun.n_test_published`, which `scored_every_published_row` compares against
    # the rows actually scored; taking both sides from the same post-read list would
    # make that comparison true by construction and `comparable_with_leaderboard`
    # meaningless. They are equal here because `_read` refuses rather than drops --
    # which is the point, not a coincidence to rely on.
    return OfficialSplit(
        key=challenge.key,
        dataset=dataset,
        holdout=holdout,
        n_train_val=len(train_smiles),
        n_test=challenge.n_test,
    )


__all__ = [
    "CHALLENGES",
    "CHALLENGE_SEEDS",
    "Challenge",
    "ChallengeFile",
    "fetch_challenge",
    "get_challenge",
    "load_challenge_split",
]
