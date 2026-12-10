"""The published challenge splits, and what is refused rather than approximated."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from admetus.data import openadmet_splits as splits
from admetus.errors import InputDataError, UsageError

TRAIN = (
    "Molecule Name,SMILES,pEC50\n"
    "E-1,CCO,5.0\n"
    "E-2,CCN,6.0\n"
    "E-3,CCC,4.0\n"
)
PHASE_1 = "Molecule Name,SMILES,pEC50\nT-1,c1ccccc1,5.5\n"
PHASE_2 = "Molecule Name,SMILES,pEC50\nT-2,CCCO,6.5\n"


@pytest.fixture
def split_dir(tmp_path, monkeypatch):
    """A challenge whose files are tiny, with the row counts it claims."""
    challenge = splits.CHALLENGES["pxr"]
    tiny = splits.Challenge(
        key=challenge.key,
        train=splits.ChallengeFile(challenge.train.name, challenge.train.sha256, 3),
        train_extra=(
            splits.ChallengeFile(
                challenge.train_extra[0].name, challenge.train_extra[0].sha256, 1
            ),
        ),
        scored=(
            splits.ChallengeFile(challenge.scored[0].name, challenge.scored[0].sha256, 1),
        ),
        unit=challenge.unit,
        target=challenge.target,
        description=challenge.description,
        leaderboard=challenge.leaderboard,
        leaderboard_metric=challenge.leaderboard_metric,
        leaderboard_spread=challenge.leaderboard_spread,
        not_comparable_because=challenge.not_comparable_because,
    )
    monkeypatch.setitem(splits.CHALLENGES, "pxr", tiny)
    (tmp_path / tiny.train.name).write_text(TRAIN, encoding="utf-8")
    (tmp_path / tiny.train_extra[0].name).write_text(PHASE_1, encoding="utf-8")
    (tmp_path / tiny.scored[0].name).write_text(PHASE_2, encoding="utf-8")
    return tmp_path


def test_an_endpoint_with_no_published_split_is_refused_not_invented():
    """A score against a partition we chose is comparable with nothing."""
    with pytest.raises(UsageError, match="no published challenge split"):
        splits.get_challenge("logd")


def test_the_refusal_names_the_command_that_does_apply():
    with pytest.raises(UsageError, match="admetus openadmet evaluate"):
        splits.get_challenge("caco2_papp_ab")


def test_only_the_set_the_final_standings_use_is_scored(split_dir):
    """Analog Set 1 was released to entrants before the final phase.

    Scoring it would score rows the leaderboard's entrants had the labels for, and
    the organisers state the final standings are evaluated strictly on Analog Set 2.
    """
    split = splits.load_challenge_split("pxr", split_dir)
    assert split.n_train_val == 4      # 3 train + 1 released at the end of phase 1
    assert split.n_test == 1           # Analog Set 2 alone
    assert split.holdout.tolist() == [False, False, False, False, True]
    assert np.array_equal(split.dataset.y[split.holdout], np.array([6.5]))


def test_the_released_half_joins_the_training_side(split_dir):
    """Entrants had it, so a comparable run has it too."""
    split = splits.load_challenge_split("pxr", split_dir)
    assert split.dataset.ids == ["E-1", "E-2", "E-3", "T-1", "T-2"]
    assert split.dataset.ids[-1] == "T-2"


def test_the_published_split_matches_the_organisers_counts():
    """4,139 + 253 trainable, 260 scored."""
    c = splits.CHALLENGES["pxr"]
    assert c.n_train_published == 4392
    assert c.n_test == 260


def test_the_identifiers_and_order_survive(split_dir):
    split = splits.load_challenge_split("pxr", split_dir)
    assert split.dataset.ids[:3] == ["E-1", "E-2", "E-3"]
    assert split.dataset.smiles[:3] == ["CCO", "CCN", "CCC"]


def test_the_provenance_names_the_revision_and_the_leaderboard(split_dir):
    split = splits.load_challenge_split("pxr", split_dir)
    assert splits.PXR_REVISION in split.dataset.provenance["source"]
    assert split.dataset.provenance["leaderboard"].startswith("https://doi.org/")


def test_a_missing_file_names_the_command_that_fetches_it(tmp_path):
    with pytest.raises(InputDataError, match="admetus openadmet benchmark fetch"):
        splits.load_challenge_split("pxr", tmp_path)


def test_a_file_without_the_label_column_is_refused(split_dir):
    """The blinded test file has the same compounds and no labels."""
    challenge = splits.CHALLENGES["pxr"]
    (split_dir / challenge.scored[0].name).write_text(
        "Molecule Name,SMILES\nT-2,CCCO\n", encoding="utf-8"
    )
    with pytest.raises(InputDataError, match="pEC50"):
        splits.load_challenge_split("pxr", split_dir)


def test_a_row_with_no_label_is_refused_rather_than_dropped(split_dir):
    """Dropping would shrink the denominator the comparability check measures against.

    `SeedRun.scored_every_published_row` compares the rows scored with the published
    count. If an unreadable row were dropped, both sides would come from the same
    shortened list and the check would pass by construction -- so a score over 512
    compounds would be reported as comparable with a leaderboard over 513.
    """
    challenge = splits.CHALLENGES["pxr"]
    (split_dir / challenge.scored[0].name).write_text(
        "Molecule Name,SMILES,pEC50\nT-2,CCCO,\n", encoding="utf-8"
    )
    with pytest.raises(InputDataError, match="is not a number"):
        splits.load_challenge_split("pxr", split_dir)


def test_the_published_count_is_the_denominator_not_what_survived_reading(split_dir):
    """`n_test` is what the split was pinned to hold."""
    split = splits.load_challenge_split("pxr", split_dir)
    assert split.n_test == splits.CHALLENGES["pxr"].n_test


def test_a_row_count_that_disagrees_with_the_pin_is_refused(split_dir):
    """The digest matched, so the bytes are right and the recorded count is wrong."""
    challenge = splits.CHALLENGES["pxr"]
    (split_dir / challenge.scored[0].name).write_text(
        "Molecule Name,SMILES,pEC50\nT-2,CCCO,6.5\nT-9,CCO,5.0\n", encoding="utf-8"
    )
    with pytest.raises(InputDataError, match="the pinned split records"):
        splits.load_challenge_split("pxr", split_dir)


def test_the_endpoint_the_challenge_defines_is_regression_on_mae():
    """MAE because that is what the leaderboard ranks on."""
    endpoint = splits.get_challenge("pxr").endpoint()
    assert endpoint.task == "regression"
    assert endpoint.metric == "mae"
    assert endpoint.source == "openadmet"


def test_the_challenge_endpoint_key_is_not_a_registered_one():
    """The challenge is a separate assay, not one of the catalogue depositions.

    Sharing a key would have `admetus openadmet train` and this protocol write their
    studies and bundles over each other.
    """
    from admetus.data.registry import OPENADMET, all_endpoints

    registered = {e.key for e in all_endpoints(OPENADMET)}
    assert {c.key for c in splits.CHALLENGES.values()} & registered == set()


def test_every_pinned_file_carries_a_digest_and_a_revision_pinned_url():
    """`main` moves, and the dataset's changelog records a SMILES correction."""
    import re

    for challenge in splits.CHALLENGES.values():
        for published in challenge.files:
            assert re.match(r"^[0-9a-f]{64}$", published.sha256)
            assert splits.PXR_REVISION in published.url
            assert "/main/" not in published.url


# --------------------------------------------------------------------------
# The command surface. No network: `fetch` is not exercised here, only the
# selection and refusal logic that decides whether it would run at all.
# --------------------------------------------------------------------------


@pytest.fixture
def runner():
    from click.testing import CliRunner

    return CliRunner()


def test_the_group_is_reachable_only_under_openadmet(runner):
    """`admetus benchmark` is the TDC protocol and must not grow a challenge option."""
    from admetus.cli.main import cli

    assert runner.invoke(cli, ["openadmet", "benchmark", "--help"]).exit_code == 0
    tdc = runner.invoke(cli, ["benchmark", "--help"])
    assert "challenge" not in tdc.output.lower()


def test_running_without_a_selection_names_what_is_available(runner):
    from admetus.cli.main import cli

    result = runner.invoke(cli, ["openadmet", "benchmark", "run"])
    assert result.exit_code != 0
    assert "Published splits: pxr" in result.output


def test_running_a_registered_endpoint_without_a_split_is_refused(runner):
    """`caco2_papp_ab` is a real endpoint; it has no published partition."""
    from admetus.cli.main import cli

    result = runner.invoke(
        cli, ["openadmet", "benchmark", "run", "--endpoint", "caco2_papp_ab"]
    )
    assert result.exit_code != 0
    assert "no published challenge split" in result.output
    assert "admetus openadmet evaluate" in result.output


def test_the_refusal_happens_before_anything_is_downloaded(runner, monkeypatch):
    """Refusing after a fetch would make a wrong flag cost a download."""
    called = []
    monkeypatch.setattr(splits, "fetch_challenge", lambda *a, **k: called.append(a))
    from admetus.cli.main import cli

    result = runner.invoke(
        cli, ["openadmet", "benchmark", "fetch", "--endpoint", "not_a_challenge"]
    )
    assert result.exit_code != 0
    assert called == []


def test_an_incomplete_run_is_not_reported_as_ok(runner, monkeypatch, tmp_path):
    """The report and the exit status have to say the same thing.

    This is the one command whose output is put beside a third party's leaderboard,
    so a run that completed two of five seeds must not exit 0 claiming ok. The TDC
    command carries a comment recording that it shipped this bug once.
    """
    import json as _json

    from admetus.cli.main import cli
    from admetus.train import official

    class ShortResult:
        def to_dict(self):
            return {"endpoint": "pxr_challenge", "n_seeds": 2, "mean": 0.5,
                    "comparable_with_leaderboard": False}

        def describe(self):
            return "pxr_challenge: 2 of 5"

    monkeypatch.setattr(splits, "load_challenge_split", lambda *a, **k: object())
    monkeypatch.setattr(official, "run_endpoint", lambda *a, **k: ShortResult())
    report = tmp_path / "r.json"
    result = runner.invoke(cli, [
        "openadmet", "benchmark", "run", "--endpoint", "pxr",
        "--report", str(report), "--data-dir", str(tmp_path),
    ])
    assert result.exit_code == 2
    assert _json.loads(report.read_text())["ok"] is False


def test_a_seed_count_outside_the_protocol_is_refused(runner, tmp_path):
    """`--seeds 7` used to be truncated to 5 and then called comparable."""
    from admetus.cli.main import cli

    for bad in ("0", "7"):
        result = runner.invoke(cli, [
            "openadmet", "benchmark", "run", "--endpoint", "pxr",
            "--seeds", bad, "--data-dir", str(tmp_path),
        ])
        assert result.exit_code != 0
        assert "--seeds must be between" in result.output


def test_the_report_carries_the_selector_as_well_as_the_endpoint_key():
    """`--endpoint pxr` selects; the result is recorded under `pxr_challenge`.

    The two differ so the challenge cannot be confused with the registered `pxr_*`
    depositions, which means a report's `endpoint` is not something a caller can
    pass back. The row carries the selector beside it rather than leaving callers
    to map one to the other.
    """
    import json as _json

    # Relative to this file, not to the working directory: run from anywhere else
    # the relative path resolved to nothing and the test failed with
    # FileNotFoundError rather than telling anyone what was wrong.
    root = pathlib.Path(__file__).resolve().parents[2]
    report = _json.loads((root / "docs" / "openadmet-challenge-report.json").read_text())
    row = report["results"][0]
    assert row["endpoint"] == splits.CHALLENGES["pxr"].key
    assert row["challenge"] == "pxr"
    assert row["challenge"] in splits.CHALLENGES


def test_a_result_without_a_compound_bootstrap_is_not_leaderboard_comparable():
    """The published standings quote a bootstrap over the scored compounds.

    Reporting a seed spread beside it puts two different quantities in one column:
    the seed spread resamples nothing -- it moves the fold assignment inside the
    training portion -- and comes out several times narrower. The rows matching is
    not enough; the interval has to be theirs too.
    """
    from admetus.train.official import OfficialResult, SeedRun

    def run(seed, primary):
        return SeedRun(seed=seed, score=0.5, n_test=260, n_train=4392, seconds=1.0,
                       n_test_published=260, primary=primary)

    seeds_only = OfficialResult(
        key="pxr_challenge", metric="mae", tuned=True, n_seeds_requested=5,
        protocol_seeds=5, runs=[run(i, {}) for i in range(1, 6)], failures=[],
    )
    assert seeds_only.bootstrap_interval is None
    assert not seeds_only.spread_comparable
    assert not seeds_only.comparable
    assert any("spread is over seeds" in r for r in seeds_only.why_not_comparable)

    with_boot = OfficialResult(
        key="pxr_challenge", metric="mae", tuned=True, n_seeds_requested=5,
        protocol_seeds=5, failures=[],
        runs=[run(i, {"ci_low": 0.5, "ci_high": 0.6}) for i in range(1, 6)],
    )
    assert with_boot.bootstrap_interval == (0.5, 0.6)
    assert with_boot.comparable


def test_the_report_never_emits_nan():
    """`json.dumps` writes NaN, which no standard parser accepts.

    A report carrying one cannot be read by the automated caller the whole --json
    contract exists for.
    """
    import json as _json

    root = pathlib.Path(__file__).resolve().parents[2]
    raw = (root / "docs" / "openadmet-challenge-report.json").read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    _json.loads(
        raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-standard {c}"))
    )


def test_the_published_protocol_differences_are_recorded_not_glossed():
    """The scored rows matching is necessary and not sufficient.

    The organisers rank on RAE and report the standard deviation over 1000 bootstrap
    iterations of a single submitted prediction set. This protocol reports MAE and a
    percentile interval over five retrained models. Each difference is written down
    so a reader is not left to assume they are the same measurement.
    """
    c = splits.CHALLENGES["pxr"]
    assert "RAE" in c.leaderboard_metric
    assert "1000 bootstrap" in c.leaderboard_spread
    assert c.not_comparable_because, "a challenge whose method differs must say how"
    joined = " ".join(c.not_comparable_because)
    for expected in ("RAE", "1000 bootstrap", "retrains", "resampling unit"):
        assert expected in joined
