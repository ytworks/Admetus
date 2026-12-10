"""Train a model and predict with it, checking the contract end to end.

Deliberately small and tuning-free so it runs in CI, but it exercises the whole
path: load, standardize, featurize, split, audit, prune, fit, save, load, predict
and append.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from admetus.bundle import load as bundle_load
from admetus.bundle import save as bundle_save
from admetus.data.loader import Dataset
from admetus.data.registry import Endpoint
from admetus.errors import InputDataError
from admetus.predict import csvio, runner
from admetus.train.trainer import train_endpoint

pytestmark = pytest.mark.slow

#: A fixture input carrying every CSV hazard at once.
TRICKY = (
    "﻿compound_id,smiles,project,note\r\n"
    '001,"CC(=O)Oc1ccccc1C(=O)O",alpha,aspirin\r\n'
    '"0,2",CCO,beta,"multi\nline note"\r\n'
    "003,CC(=O)[O-].[Na+],alpha,salt\r\n"
    '004,not_a_molecule,gamma,"should fail"\r\n'
    "005,CCO,beta,duplicate of row 2"
)


def synthetic_endpoint(key: str = "fixture") -> Endpoint:
    return Endpoint(
        key=key,
        tdc_name="Fixture",
        dataverse_id=1,
        task="classification",
        metric="auroc",
        unit="binary",
        in_official_group=False,
        description="synthetic fixture",
    )


def synthetic_dataset(n: int = 420) -> Dataset:
    """Distinct molecules over many scaffolds, with a learnable label.

    Two properties the fixture has to have, both learned the hard way:

    The label must be a function of the structure, not a random draw. Two
    molecules the featurizer cannot distinguish must not carry different labels,
    or the leakage audit correctly discards the training set as contradictory.

    The label must not be determined by the scaffold either. Scaffold-grouped
    cross-validation cannot stratify when the group decides the class, and the
    splitter rightly refuses. So the scaffold varies independently of the label,
    and the substituent carries the signal.
    """
    cores = [
        "c1ccccc1", "c1ccncc1", "c1ccsc1", "C1CCCCC1", "c1ccc2ccccc2c1", "C1CCNCC1",
        "c1cc[nH]c1", "C1CCOCC1", "c1ccc(cc1)", "C1CCCC1", "c1cnc[nH]1", "C1CCCNC1",
    ]
    #: Polar substituents are the positive class; the scaffold says nothing.
    polar = ["O", "N", "C(=O)O", "C(=O)N", "S(=O)(=O)N", "OC"]
    apolar = ["C", "CC", "F", "Cl", "C(C)C", "CCC"]

    smiles: list[str] = []
    labels: list[float] = []
    seen: set[str] = set()
    index = 0
    while len(smiles) < n and index < 10_000:
        core = cores[index % len(cores)]
        positive = (index // len(cores)) % 2 == 0
        pool = polar if positive else apolar
        group = pool[(index // (len(cores) * 2)) % len(pool)]
        chain = "C" * ((index // (len(cores) * 2 * len(pool))) % 3 + 1)
        candidate = core + chain + group
        index += 1
        if candidate in seen:
            continue
        seen.add(candidate)
        smiles.append(candidate)
        labels.append(1.0 if positive else 0.0)
    return Dataset(
        key="fixture",
        ids=[str(i) for i in range(len(smiles))],
        smiles=smiles,
        y=np.asarray(labels, dtype=np.float64),
        task="classification",
        provenance={"n_rows": len(smiles), "source": "synthetic"},
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Train once and reuse, since even an untuned fit is not free."""
    directory = tmp_path_factory.mktemp("models")
    endpoint = synthetic_endpoint()
    model = train_endpoint(
        synthetic_endpoint(), synthetic_dataset(), folds=3, seed=0, tune=False,
        num_threads=2, bootstrap_resamples=50,
    )
    path = bundle_save.save(model, directory)
    return endpoint, model, path



@pytest.fixture(scope="module")
def trained_under_a_registry_key(tmp_path_factory):
    """The same tiny model, saved under a key the CLI's registry knows.

    The CLI resolves ``--endpoint`` through the registry, so a bundle named after the
    fixture cannot be reached from the command line at all. `dili` is a binary
    classification endpoint, which is what the fixture trains.
    """
    directory = tmp_path_factory.mktemp("cli-models")
    model = train_endpoint(
        synthetic_endpoint("dili"), synthetic_dataset(), folds=3, seed=0, tune=False,
        num_threads=2, bootstrap_resamples=50,
    )
    bundle_save.save(model, directory)
    return directory


def test_strict_says_the_same_thing_on_stdout_and_in_the_report(trained_under_a_registry_key, tmp_path):
    """One status, decided before either copy is written.

    The fixture input holds one unparseable molecule, so `--strict` has to refuse.
    The exit code was 4 and the report said so, but the JSON document on standard
    output had already been emitted with `ok: true`: the status was settled after it
    went out. A caller reading stdout and a caller reading the report disagreed about
    the same run.
    """
    from click.testing import CliRunner

    from admetus.cli.main import cli

    source = tmp_path / "in.csv"
    source.write_bytes(TRICKY.encode("utf-8"))
    report = tmp_path / "report.json"
    bundle_load.load.cache_clear()

    result = CliRunner().invoke(
        cli,
        ["predict", "--models-dir", str(trained_under_a_registry_key), "--endpoint", "dili",
         "-i", str(source), "--strict", "--json", "--report", str(report)],
    )

    assert result.exit_code == 4, result.output
    on_stdout = json.loads(result.output)
    in_report = json.loads(report.read_text(encoding="utf-8"))
    assert on_stdout["ok"] is False
    assert in_report["ok"] is False
    assert on_stdout["exit_code"] == in_report["exit_code"] == 4
    # The report carries the status and the counts, not the predictions.
    assert "predictions" in on_stdout
    assert "predictions" not in in_report


def test_a_run_that_succeeds_says_so_in_both_places(trained_under_a_registry_key, tmp_path):
    """And without --strict the same input is a success with one reported failure."""
    from click.testing import CliRunner

    from admetus.cli.main import cli

    source = tmp_path / "in.csv"
    source.write_bytes(TRICKY.encode("utf-8"))
    report = tmp_path / "report.json"
    destination = tmp_path / "out.csv"
    bundle_load.load.cache_clear()

    result = CliRunner().invoke(
        cli,
        ["predict", "--models-dir", str(trained_under_a_registry_key), "--endpoint", "dili",
         "-i", str(source), "-o", str(destination), "--json", "--report", str(report)],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["ok"] is True
    in_report = json.loads(report.read_text(encoding="utf-8"))
    assert in_report["ok"] is True
    assert in_report["molecules"]["n_failed"] == 1


def test_training_produces_a_complete_bundle(trained):
    _, model, path = trained
    assert (path / "bundle.json").is_file()
    assert (path / "columns.npz").is_file()
    # No applicability-domain reference: the flag it served was removed after it
    # measured as uninformative at 16 of 29 endpoints.
    assert not (path / "ad_reference.npz").exists()
    assert len(list(path.glob("fold_*.txt"))) == model.n_boosters == 3

    record = json.loads((path / "bundle.json").read_text())
    assert record["featurizer"]["spec_sha256"]
    assert record["featurizer"]["column_sha256"]
    assert record["featurizer"]["golden_fingerprint"]
    # The cross-validation score must be marked as what it is.
    assert record["cross_validation"]["cv_score_biased"] is True
    # The held-out metric must carry its uncertainty.
    primary = record["metrics"]["primary"]
    assert primary["ci_low"] <= primary["value"] <= primary["ci_high"]


def test_the_bundle_verifies_and_reloads_identically(trained):
    _, model, path = trained
    ok, problems = bundle_load.verify(path)
    assert ok, problems

    bundle_load.load.cache_clear()
    loaded = bundle_load.load(str(path))
    assert loaded.n_boosters == model.n_boosters
    assert loaded.basis.n_cols == model.basis.n_cols
    assert loaded.spec.spec_sha256 == model.spec.spec_sha256


def test_a_bundle_from_a_different_column_space_is_refused(trained, tmp_path):
    import shutil

    _, _, path = trained
    copy = tmp_path / "tampered"
    shutil.copytree(path, copy)
    record = json.loads((copy / "bundle.json").read_text())
    record["featurizer"]["column_sha256"] = "0" * 64
    (copy / "bundle.json").write_text(json.dumps(record))

    bundle_load.load.cache_clear()
    with pytest.raises(bundle_load.SpecMismatchError, match="retained columns"):
        bundle_load.load(str(copy))


def _predict(path, tmp_path, **overrides):
    source = tmp_path / "in.csv"
    source.write_bytes(TRICKY.encode("utf-8"))
    destination = tmp_path / "out.csv"
    bundle_load.load.cache_clear()
    model = bundle_load.load(str(path))
    options = runner.Options(jobs=1, **overrides)
    report = runner.run(source, destination, [model], options)
    return source, destination, report


def test_predict_appends_columns_and_keeps_everything_else(trained, tmp_path):
    _, _, path = trained
    source, destination, report = _predict(path, tmp_path)

    original = list(csvio.read_records(source, csvio.sniff(source)))
    produced = list(csvio.read_records(destination, csvio.sniff(destination)))

    # Six records: the header plus five data rows.
    assert len(produced) == len(original) == 6
    for new, old in zip(produced, original):
        assert new.fields[: len(old.fields)] == old.fields

    header = produced[0].fields
    assert header[4:] == ["fixture", "fixture_ens_sd", "admetus_error"]
    assert report.added_columns == header[4:]


def test_the_passthrough_bytes_are_unchanged(trained, tmp_path):
    """Strip the appended fields and the file must be byte-identical to the input."""
    _, _, path = trained
    source, destination, _ = _predict(path, tmp_path)
    original = source.read_bytes()

    dialect = csvio.sniff(destination)
    # Three appended fields now: the prediction, the ensemble spread and the error
    # column. The domain flag went with the applicability-domain machinery.
    n_appended = 3
    rebuilt = b""
    for record in csvio.read_records(destination, dialect):
        body = record.body.rsplit(",", n_appended)[0]
        rebuilt += (body + record.terminator).encode("utf-8")
    assert rebuilt == original


def test_an_unparseable_molecule_is_reported_not_substituted(trained, tmp_path):
    _, _, path = trained
    _, destination, report = _predict(path, tmp_path)
    rows = list(csvio.read_records(destination, csvio.sniff(destination)))
    bad = rows[4]
    assert bad.fields[1] == "not_a_molecule"
    assert bad.fields[4] == ""           # no prediction
    assert "could not parse" in bad.fields[-1]
    assert report.n_failed == 1
    # The fixture has five data rows; one bad row is not a failed run.
    assert report.n_rows == 5


def test_a_repeated_molecule_is_featurized_once_and_predicted_the_same(trained, tmp_path):
    _, _, path = trained
    _, destination, report = _predict(path, tmp_path)
    rows = list(csvio.read_records(destination, csvio.sniff(destination)))
    assert rows[2].fields[1] == rows[5].fields[1] == "CCO"
    assert rows[2].fields[4] == rows[5].fields[4]
    # Four distinct strings across five rows, three of which featurize.
    assert report.n_unique_raw == 4
    assert report.n_featurized == 3


def test_a_salt_is_featurized_as_published(trained, tmp_path):
    """Standardization was an addition, and it changed which molecule was seen.

    The fixture holds a sodium acetate row. It used to be reduced to its free base
    before fingerprinting; now it is fingerprinted as written, which is what the
    reference implementation does.
    """
    _, _, path = trained
    _, _, report = _predict(path, tmp_path)
    assert report.n_standardization_changed == 0


def test_classification_output_is_a_probability(trained, tmp_path):
    _, _, path = trained
    _, destination, _ = _predict(path, tmp_path)
    for record in list(csvio.read_records(destination, csvio.sniff(destination)))[1:]:
        if record.fields[4]:
            assert 0.0 <= float(record.fields[4]) <= 1.0


def test_worker_count_does_not_change_the_output(trained, tmp_path):
    _, _, path = trained
    source = tmp_path / "in.csv"
    source.write_bytes(TRICKY.encode("utf-8"))
    bundle_load.load.cache_clear()
    model = bundle_load.load(str(path))

    outputs = []
    for jobs in (1, 2):
        destination = tmp_path / f"out_{jobs}.csv"
        runner.run(source, destination, [model], runner.Options(jobs=jobs, batch_size=2))
        outputs.append(destination.read_bytes())
    assert outputs[0] == outputs[1]


def test_a_column_prefix_namespaces_everything(trained, tmp_path):
    _, _, path = trained
    _, _, report = _predict(path, tmp_path, column_prefix="admet_")
    assert all(name.startswith("admet_") for name in report.added_columns)


def test_a_colliding_column_name_is_renamed(trained, tmp_path):
    _, _, path = trained
    source = tmp_path / "collide.csv"
    source.write_text("id,smiles,fixture\n1,CCO,existing\n", encoding="utf-8")
    destination = tmp_path / "out.csv"
    bundle_load.load.cache_clear()
    report = runner.run(
        source, destination, [bundle_load.load(str(path))], runner.Options(jobs=1)
    )
    assert "fixture_admetus" in report.added_columns
    assert destination.read_text(encoding="utf-8").splitlines()[1].startswith("1,CCO,existing,")


def test_a_given_holdout_replaces_the_scaffold_split():
    """The official protocol's path: the published test rows are the ones scored.

    Checks what the protocol depends on -- that the rows handed in as the holdout are
    exactly the rows measured, and that the record says the split was given rather
    than derived, so a number from this path cannot be mistaken for a scaffold one.
    """
    dataset = synthetic_dataset()
    holdout = np.zeros(len(dataset), dtype=bool)
    holdout[-120:] = True

    model = train_endpoint(
        synthetic_endpoint(), dataset, folds=3, seed=0, tune=False,
        num_threads=2, bootstrap_resamples=0, holdout=holdout,
    )

    assert model.provenance["split"] == "given (published benchmark split)"
    assert model.provenance["test_fraction"] is None
    # The scored rows are the holdout's, less any molecule the featurizer could not
    # read -- which drops out of whichever side it was on rather than moving sides.
    n_failed = model.provenance["n_featurize_failures"]
    assert model.provenance["n_test"] == model.test_metrics["n_test"]
    assert 120 - n_failed <= model.provenance["n_test"] <= 120
    assert model.provenance["n_train"] <= len(dataset) - model.provenance["n_test"]


def test_a_holdout_of_the_wrong_shape_is_refused():
    dataset = synthetic_dataset()
    with pytest.raises(InputDataError, match="holdout mask has shape"):
        train_endpoint(
            synthetic_endpoint(), dataset, folds=3, seed=0, tune=False,
            holdout=np.zeros(len(dataset) - 1, dtype=bool),
        )


def test_a_holdout_that_leaves_nothing_to_measure_is_refused():
    dataset = synthetic_dataset()
    with pytest.raises(InputDataError, match="nothing can be measured"):
        train_endpoint(
            synthetic_endpoint(), dataset, folds=3, seed=0, tune=False,
            holdout=np.zeros(len(dataset), dtype=bool),
        )




# --------------------------------------------------------------------------
# The same cycle under the second dataset source.
#
# The point is not that a second registry exists but that the featurize -> train ->
# bundle -> predict path is literally the same code, and that what a bundle records
# is enough to keep the two apart afterwards.
# --------------------------------------------------------------------------


def openadmet_endpoint(key: str = "logd") -> Endpoint:
    """A real OpenADMET key, with the fixture's own data behind it.

    A real key because the CLI resolves ``--endpoint`` through the registry; the
    fixture's data because the published deposition is 26,425 rows and this is a test.

    The task and the metric are taken from the registry rather than chosen, even
    though a classification fixture would be easier to generate labels for. Nothing
    in the pipeline cross-checks a bundle's recorded task against the registry --
    `verify` checks the spec, the columns, the fingerprint, the boosters and the
    source, not the task -- so a fixture that disagreed would install, verify and
    serve, and `admetus openadmet endpoints --json` would advertise a column in log
    units while the bundle emitted a probability into it. The fixture must not pin
    that gap as acceptable.
    """
    from admetus.data.registry import OPENADMET, DatasetFile, get_endpoint

    published = get_endpoint(key, OPENADMET)
    return Endpoint(
        key=published.key,
        tdc_name=published.tdc_name,
        source=OPENADMET,
        datafile=DatasetFile(
            name=key, url="https://example.invalid/x.parquet", filename=f"{key}.parquet",
            fmt="parquet", smiles_column="OPENADMET_CANONICAL_SMILES",
            id_column="OPENADMET_INCHIKEY",
        ),
        target=published.target,
        endpoint_type=published.endpoint_type,
        task=published.task,
        metric=published.metric,
        unit=published.unit,
        in_official_group=False,
        description="synthetic fixture standing in for an OpenADMET deposition",
    )


def openadmet_dataset(n: int = 420) -> Dataset:
    """The synthetic molecules with a continuous label, since every OpenADMET
    endpoint is a regression.

    The label stays a function of the structure, for the reason the classification
    fixture's docstring gives: a label independent of the structure leaves the model
    nothing to learn and the metrics come out at chance.
    """
    base = synthetic_dataset(n)
    return Dataset(
        key="logd",
        ids=base.ids,
        smiles=base.smiles,
        # The binary label becomes a separation of two populations with overlap, so
        # the regression has signal without being trivially invertible.
        y=np.asarray(
            [2.0 + 1.5 * y + 0.1 * (i % 7) for i, y in enumerate(base.y)], dtype=float
        ),
        task="regression",
        provenance=dict(base.provenance),
    )


@pytest.fixture(scope="module")
def trained_openadmet(tmp_path_factory):
    directory = tmp_path_factory.mktemp("openadmet-models")
    model = train_endpoint(
        openadmet_endpoint(), openadmet_dataset(), folds=3, seed=0, tune=False,
        num_threads=2, bootstrap_resamples=50,
    )
    path = bundle_save.save(model, directory)
    return directory, path


def test_an_openadmet_bundle_trains_and_records_its_source(trained_openadmet):
    directory, path = trained_openadmet
    meta = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    assert meta["endpoint"]["source"] == "openadmet"
    assert meta["endpoint"]["key"] == "logd"
    assert meta["endpoint"]["target"] == "LogD"
    assert path.name == "logd"
    # What the bundle records has to be what the registry advertises, because the
    # output-column schema callers plan from is built from the registry while the
    # values come from the bundle.
    from admetus.data.registry import OPENADMET, get_endpoint

    published = get_endpoint("logd", OPENADMET)
    assert meta["endpoint"]["task"] == published.task
    assert meta["endpoint"]["metric"] == published.metric
    assert meta["endpoint"]["unit"] == published.unit


def test_an_openadmet_bundle_verifies_in_its_own_root_and_not_the_other(trained_openadmet):
    directory, path = trained_openadmet
    ok, _ = bundle_load.verify(path, check_fingerprint=False, expect_source="openadmet")
    assert ok
    ok, problems = bundle_load.verify(path, check_fingerprint=False, expect_source="tdc")
    assert not ok
    assert any("dataset source" in p for p in problems)


def test_predict_reaches_an_openadmet_bundle_only_through_its_own_group(
    trained_openadmet, tmp_path
):
    """The two groups share one `predict`; the source decides what it can see."""
    from click.testing import CliRunner

    from admetus.cli.main import cli

    directory, _ = trained_openadmet
    source_csv = tmp_path / "in.csv"
    source_csv.write_text("id,smiles\n1,CCO\n", encoding="utf-8")

    bundle_load.load.cache_clear()
    runner = CliRunner()
    out = tmp_path / "out.csv"
    result = runner.invoke(cli, [
        "openadmet", "predict", "-i", str(source_csv), "-o", str(out),
        "--models-dir", str(directory), "--endpoint", "logd",
    ])
    assert result.exit_code == 0, result.output
    assert "logd" in out.read_text(encoding="utf-8").splitlines()[0]

    # The same bundle, the same directory, through the other group: refused on the
    # key, because `logd` is not a TDC endpoint.
    result = runner.invoke(cli, [
        "predict", "-i", str(source_csv), "-o", str(tmp_path / "x.csv"),
        "--models-dir", str(directory), "--endpoint", "logd",
    ])
    assert result.exit_code != 0
    assert "unknown endpoint 'logd'" in result.output


def test_train_replaces_a_bundle_sitting_under_another_endpoints_name(tmp_path, monkeypatch):
    """End to end, not just the check in isolation.

    The first version of this test called the name-checking function directly, which
    would still have passed if `train` forgot to call it -- and `train` was the one
    caller that forgot, three rounds running. This one goes through the CLI as a user
    does: put the wrong model in place, run `train`, see the right model come back;
    then run `train` again and see it skip.

    Only the dataset read is substituted, because the registry pins a digest for the
    real file and this fixture is not it. Everything the test is about -- the
    skip-or-replace decision, the save, the record -- is the real code path.
    """
    import json as _json

    from click.testing import CliRunner

    from admetus.cli.main import cli
    from admetus.data import loader as loader_module

    models = tmp_path / "models"
    model = train_endpoint(
        synthetic_endpoint("dili"), synthetic_dataset(), folds=3, seed=0, tune=False,
        num_threads=2, bootstrap_resamples=20,
    )
    bundle_save.save(model, models)
    (models / "dili").rename(models / "ames")
    assert _json.loads((models / "ames" / "bundle.json").read_text())["endpoint"]["key"] == "dili"

    monkeypatch.setattr(loader_module, "load", lambda endpoint, directory, **kw: synthetic_dataset())

    bundle_load.load.cache_clear()
    runner = CliRunner()
    args = [
        "train", "--endpoint", "ames", "--no-tune", "--folds", "3", "--bootstrap", "20",
        "--jobs", "2", "--data-dir", str(tmp_path), "--models-dir", str(models),
    ]
    first = runner.invoke(cli, args)
    assert first.exit_code == 0, first.output
    recorded = _json.loads((models / "ames" / "bundle.json").read_text())["endpoint"]["key"]
    assert recorded == "ames", "train left another endpoint's bundle in place"

    # And a correctly placed bundle is still skipped, as it always was.
    second = runner.invoke(cli, args)
    assert second.exit_code == 0, second.output
    assert "skipped" in second.output
    bundle_load.load.cache_clear()
