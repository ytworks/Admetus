"""Packaging and installing bundles.

No network: the manifest is read from a local directory, which is the same code path
an installer takes once the base is a URL prefix instead of a folder.

The bundle here is a hand-built fixture rather than a trained model. That is the
point of the unit: these tests are about digests, archive safety and refusal, and a
real fit would make them slow without making them say more. The round trip through a
genuinely trained bundle is covered in the integration tests.
"""

from __future__ import annotations

import json
import tarfile

import numpy as np
import pytest

from admetus.bundle import manifest as mf
from admetus.errors import ModelError, NetworkError


def _real_booster(n_features: int) -> str:
    """A genuine one-tree LightGBM model of the given width.

    Has to be genuine: `verify` loads every booster in a child process and compares
    its width with the bundle's basis, because a hand-written stub is exactly what a
    damaged file looks like, and an intact model of the wrong width is exactly what a
    bundle from another feature preset looks like. Both are things the verifier is
    for.
    """
    import lightgbm as lgb
    import numpy as _np

    rng = _np.random.default_rng(0)
    x = rng.random((40, n_features))
    y = (x[:, 0] > 0.5).astype(float)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 2, "min_data_in_leaf": 1,
         "feature_pre_filter": False, "seed": 0},
        lgb.Dataset(x, label=y),
        num_boost_round=1,
    )
    return booster.model_to_string()


def make_bundle(models_dir, key="dili", n_boosters=1, golden=None):
    """Write a directory that verifies, fingerprint included unless told otherwise.

    Keyed to a real endpoint, because a manifest may only name one the registry
    publishes: the models directory also holds the tuning store, and a well-shaped
    key like `studies` would have the installer delete its own search history.
    """
    from admetus.bundle.save import golden_fingerprint
    from admetus.chem.spec import get_spec

    spec = get_spec()
    golden = golden_fingerprint(spec) if golden is None else golden
    directory = models_dir / key
    directory.mkdir(parents=True)
    kept = np.asarray([1, 5, 9, 17], dtype=np.int32)
    np.savez_compressed(directory / "columns.npz", kept_indices=kept)
    np.savez_compressed(
        directory / "ad_reference.npz",
        packed=np.zeros((2, spec.morgan_bits // 8), dtype=np.uint8),
        popcount=np.zeros(2, dtype=np.int32),
    )
    for index in range(n_boosters):
        (directory / f"fold_{index}.txt").write_text(
            _real_booster(int(kept.size)), encoding="utf-8"
        )
    # A training by-product that must not be published.
    (directory / "optuna.sqlite").write_bytes(b"not a model")
    (directory / "bundle.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "created_at": "2026-11-27T00:00:00+00:00",
                "endpoint": {
                    "key": key, "task": "classification", "metric": "auroc",
                    "unit": "binary", "in_official_group": False,
                },
                "featurizer": {
                    "spec": spec.to_dict(),
                    "spec_sha256": spec.spec_sha256,
                    "column_sha256": spec.column_sha256(kept),
                    "n_raw_features": spec.n_features,
                    "n_features": int(kept.size),
                    "golden_fingerprint": golden,
                },
                "model": {"n_boosters": n_boosters, "num_boost_round": 10, "params": {}},
                "metrics": {"primary": {"value": 0.9, "ci_low": 0.8, "ci_high": 0.95, "n": 50}},
                "libraries": {"admetus": "0.0.0"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return directory


def test_packaging_writes_a_manifest_naming_every_file_and_its_digest(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    manifest = mf.build(models, tmp_path / "dist")

    assert manifest["n_bundles"] == 1
    entry = manifest["bundles"][0]
    assert entry["endpoint"] == "dili"
    assert entry["archive_sha256"] and len(entry["archive_sha256"]) == 64
    names = sorted(f["name"] for f in entry["files"])
    assert names == ["ad_reference.npz", "bundle.json", "columns.npz", "fold_0.txt"]
    # The record a caller reads before downloading anything.
    assert entry["held_out"]["value"] == 0.9
    assert entry["feature_set"] == "morgan_p23"
    assert (tmp_path / "dist" / mf.MANIFEST_FILE).is_file()


def test_the_study_database_is_not_published(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    mf.build(models, tmp_path / "dist")
    with tarfile.open(tmp_path / "dist" / "dili.tar.gz") as tar:
        assert not any(name.endswith(".sqlite") for name in tar.getnames())


def test_packaging_twice_gives_identical_bytes(tmp_path):
    """A digest in the manifest describes the model, not when tar ran."""
    models = tmp_path / "models"
    make_bundle(models)
    first = mf.build(models, tmp_path / "one")["bundles"][0]["archive_sha256"]
    second = mf.build(models, tmp_path / "two")["bundles"][0]["archive_sha256"]
    assert first == second


def test_a_bundle_that_does_not_verify_is_refused(tmp_path):
    models = tmp_path / "models"
    directory = make_bundle(models)
    (directory / "fold_0.txt").unlink()
    with pytest.raises(ModelError, match="does not verify"):
        mf.build(models, tmp_path / "dist")


def test_an_empty_models_directory_is_refused(tmp_path):
    with pytest.raises(ModelError, match="nothing to publish"):
        mf.build(tmp_path / "models", tmp_path / "dist")


def test_asking_for_an_endpoint_with_no_bundle_names_it(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    with pytest.raises(ModelError, match="no bundle for herg"):
        mf.build(models, tmp_path / "dist", keys=["herg"])


def test_install_round_trips_the_bundle(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    mf.build(models, tmp_path / "dist")

    manifest, base = mf.read_manifest(str(tmp_path / "dist"), tmp_path / "cache")
    results = mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")

    assert [r["installed"] for r in results] == [True]
    assert results[0]["ok"] is True
    installed = tmp_path / "installed" / "dili"
    assert sorted(p.name for p in installed.iterdir()) == [
        "ad_reference.npz", "bundle.json", "columns.npz", "fold_0.txt"
    ]


def test_an_already_installed_bundle_is_left_alone(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    mf.build(models, tmp_path / "dist")
    manifest, base = mf.read_manifest(str(tmp_path / "dist"), tmp_path / "cache")

    mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")
    again = mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")
    assert again == [{"endpoint": "dili", "installed": False, "reason": "already present"}]


def test_an_archive_whose_digest_disagrees_is_not_unpacked(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    mf.build(models, tmp_path / "dist")
    archive = tmp_path / "dist" / "dili.tar.gz"
    archive.write_bytes(archive.read_bytes() + b"tampered")

    manifest, base = mf.read_manifest(str(tmp_path / "dist"), tmp_path / "cache")
    results = mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")

    assert results[0]["installed"] is False
    assert "digest" in results[0]["reason"]
    assert not (tmp_path / "installed" / "dili").exists()


def test_an_archive_member_outside_the_bundle_is_refused(tmp_path):
    """A manifest can be honest about bytes that still hold a hostile path."""
    dist = tmp_path / "dist"
    dist.mkdir()
    archive = dist / "dili.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        payload = tmp_path / "payload"
        payload.write_text("x", encoding="utf-8")
        tar.add(payload, arcname="../escaped.txt")

    from admetus.data.download import sha256_file

    manifest = {
        "manifest_version": 1, "n_bundles": 1,
        "bundles": [{
            "endpoint": "dili", "archive": "dili.tar.gz",
            "archive_sha256": sha256_file(archive), "archive_bytes": archive.stat().st_size,
            "files": [],
        }],
    }
    (dist / mf.MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")

    read, base = mf.read_manifest(str(dist), tmp_path / "cache")
    results = mf.install(read, base, tmp_path / "installed", tmp_path / "cache")
    assert results[0]["installed"] is False
    assert "not a file of the" in results[0]["reason"]
    assert not (tmp_path / "escaped.txt").exists()


def test_a_manifest_that_is_not_one_is_refused(tmp_path):
    path = tmp_path / mf.MANIFEST_FILE
    path.write_text('{"something": "else"}', encoding="utf-8")
    with pytest.raises(NetworkError, match="does not look like a model manifest"):
        mf.read_manifest(str(path), tmp_path)


def test_a_missing_manifest_says_where_it_looked(tmp_path):
    with pytest.raises(NetworkError, match="no manifest at"):
        mf.read_manifest(str(tmp_path / "absent"), tmp_path)


def test_asking_the_manifest_for_an_endpoint_it_lacks_is_refused(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    mf.build(models, tmp_path / "dist")
    manifest, base = mf.read_manifest(str(tmp_path / "dist"), tmp_path / "cache")
    with pytest.raises(ModelError, match="no bundle for herg"):
        mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache", keys=["herg"])


def test_a_candidate_that_does_not_verify_never_replaces_a_working_bundle(tmp_path):
    """The working copy is wanted most exactly when the incoming one is broken.

    `models pull --overwrite` used to delete the target and then verify what it had
    unpacked, so an incompatible bundle cost the operator a working one. Worse, the
    retry without --overwrite then said "already present", because that check
    skipped the fingerprint.
    """
    models = tmp_path / "models"
    make_bundle(models)                      # the working copy, fingerprint and all
    mf.build(models, tmp_path / "dist")      # a release of it

    # Now publish a release whose fingerprint belongs to a different install.
    other = tmp_path / "other"
    make_bundle(other, golden="deadbeef")
    mf.build(other, tmp_path / "bad")

    installed = tmp_path / "installed"
    good, base = mf.read_manifest(str(tmp_path / "dist"), tmp_path / "cache")
    mf.install(good, base, installed, tmp_path / "cache")
    working = (installed / "dili" / "bundle.json").read_text()

    bad, bad_base = mf.read_manifest(str(tmp_path / "bad"), tmp_path / "cache")
    results = mf.install(bad, bad_base, installed, tmp_path / "cache", overwrite=True)

    assert results[0]["installed"] is False
    assert results[0]["ok"] is False
    assert "nothing was replaced" in results[0]["reason"]
    # The working bundle is untouched, and no staging directory is left behind.
    assert (installed / "dili" / "bundle.json").read_text() == working
    assert not list(installed.glob(".*.incoming"))


def test_an_existing_bundle_that_does_not_verify_here_is_not_called_present(tmp_path):
    models = tmp_path / "models"
    make_bundle(models)
    mf.build(models, tmp_path / "dist")
    manifest, base = mf.read_manifest(str(tmp_path / "dist"), tmp_path / "cache")

    installed = tmp_path / "installed"
    make_bundle(installed, golden="deadbeef")   # a local bundle from another install

    results = mf.install(manifest, base, installed, tmp_path / "cache")

    # Not "already present": the local copy does not work here, so the published
    # one is installed over it.
    assert results[0]["installed"] is True
    assert results[0]["ok"] is True


def test_a_manifest_endpoint_key_that_is_a_path_is_refused(tmp_path):
    """The key becomes a directory name under the models directory."""
    import json as _json

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / mf.MANIFEST_FILE).write_text(
        _json.dumps({
            "manifest_version": 1, "n_bundles": 1,
            "bundles": [{"endpoint": "../../escaped", "archive": "x.tar.gz",
                         "archive_sha256": "0" * 64, "archive_bytes": 1, "files": []}],
        }),
        encoding="utf-8",
    )
    manifest, base = mf.read_manifest(str(dist), tmp_path / "cache")
    with pytest.raises(NetworkError, match="not a usable key"):
        mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")


def test_a_manifest_archive_name_that_is_a_path_is_refused(tmp_path):
    import json as _json

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / mf.MANIFEST_FILE).write_text(
        _json.dumps({
            "manifest_version": 1, "n_bundles": 1,
            "bundles": [{"endpoint": "dili", "archive": "../../etc/passwd",
                         "archive_sha256": "0" * 64, "archive_bytes": 1, "files": []}],
        }),
        encoding="utf-8",
    )
    manifest, base = mf.read_manifest(str(dist), tmp_path / "cache")
    with pytest.raises(NetworkError, match="not a plain filename"):
        mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")


def test_a_truncated_fold_is_caught_before_it_replaces_anything(tmp_path):
    """Counting fold files is not checking them.

    A bundle with one truncated fold packaged and installed cleanly, both commands
    exiting 0, and then the prediction that worked before the update failed with
    `LightGBMError: Unknown model format` -- after the working bundle was gone.
    """
    models = tmp_path / "models"
    directory = make_bundle(models)
    fold = directory / "fold_0.txt"
    fold.write_text(fold.read_text().split("end of trees")[0], encoding="utf-8")

    with pytest.raises(ModelError, match="cut short"):
        mf.build(models, tmp_path / "dist")


def test_a_fold_missing_its_last_bytes_is_caught_too(tmp_path):
    """The marker a complete model ends with is not proof the model is complete.

    A real fold short by two bytes keeps that marker, passed the structural check,
    packaged and installed with both commands exiting 0, and then failed the first
    prediction when LightGBM read its trailing metadata. Only loading it settles it.
    """
    models = tmp_path / "models"
    directory = make_bundle(models)
    fold = directory / "fold_0.txt"
    fold.write_bytes(fold.read_bytes()[:-2])

    with pytest.raises(ModelError, match="could not be loaded by LightGBM"):
        mf.build(models, tmp_path / "dist")


def test_a_fold_of_the_wrong_width_is_caught_though_it_loads(tmp_path):
    """An intact booster from another feature preset is not a damaged file.

    Nothing about reading it says anything is wrong; it has to be compared with the
    basis the bundle ships, or it loads cleanly and predicts on the wrong width.
    """
    models = tmp_path / "models"
    directory = make_bundle(models)
    (directory / "fold_0.txt").write_text(_real_booster(7), encoding="utf-8")

    with pytest.raises(ModelError, match="different feature space"):
        mf.build(models, tmp_path / "dist")


def test_the_tuning_store_cannot_be_named_as_an_endpoint(tmp_path):
    """`studies` is a well-shaped key and a directory this project owns."""
    import json as _json

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / mf.MANIFEST_FILE).write_text(
        _json.dumps({
            "manifest_version": 1, "n_bundles": 1,
            "bundles": [{"endpoint": "studies", "archive": "studies.tar.gz",
                         "archive_sha256": "0" * 64, "archive_bytes": 1, "files": []}],
        }),
        encoding="utf-8",
    )
    manifest, base = mf.read_manifest(str(dist), tmp_path / "cache")
    with pytest.raises(NetworkError, match="keeps for itself"):
        mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")


def test_an_archive_whose_bundle_is_for_another_endpoint_is_refused(tmp_path):
    """Correct member names are not proof of correct contents.

    The member-path check catches an archive whose files sit under the wrong
    directory. This is the case it cannot catch: members named for the endpoint being
    installed, holding a record that says it is a different model.
    """
    import gzip
    import io
    import json as _json

    from admetus.data.download import sha256_file

    models = tmp_path / "models"
    directory = make_bundle(models, key="dili")

    # Repack dili's files as if they were herg's, member names included.
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for path in sorted(directory.iterdir()):
            if path.suffix not in (".json", ".npz", ".txt"):
                continue
            info = tar.gettarinfo(str(path), arcname=f"herg/{path.name}")
            with path.open("rb") as handle:
                tar.addfile(info, handle)
    dist = tmp_path / "dist"
    dist.mkdir()
    archive = dist / "herg.tar.gz"
    with archive.open("wb") as out, gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as gz:
        gz.write(raw.getvalue())

    (dist / mf.MANIFEST_FILE).write_text(
        _json.dumps({
            "manifest_version": 1, "n_bundles": 1,
            "bundles": [{"endpoint": "herg", "archive": "herg.tar.gz",
                         "archive_sha256": sha256_file(archive),
                         "archive_bytes": archive.stat().st_size, "files": []}],
        }),
        encoding="utf-8",
    )

    manifest, base = mf.read_manifest(str(dist), tmp_path / "cache")
    results = mf.install(manifest, base, tmp_path / "installed", tmp_path / "cache")

    assert results[0]["installed"] is False
    assert "not 'herg'" in results[0]["problems"][0]
    assert not (tmp_path / "installed" / "herg").exists()


def test_a_bundle_recording_retired_post_processing_is_refused(tmp_path):
    """A bundle whose output was mapped before reporting cannot be served here.

    A pre-refactor VDss bundle records a log10 transform. Serving it with the current
    code printed -0.583615 where its own record means 0.260846 L/kg -- the model's own
    output read as though it were the published scale. The mapping code is gone, so
    there is no migration and the bundle is refused by name.
    """
    import json as _json

    from admetus.bundle.load import retired_post_processing, verify

    models = tmp_path / "models"
    directory = make_bundle(models)
    record = _json.loads((directory / "bundle.json").read_text())
    record["transform"] = {"name": "log10_safe", "floor": 0.005}
    (directory / "bundle.json").write_text(_json.dumps(record), encoding="utf-8")

    assert retired_post_processing(record) == ["transform"]
    ok, problems = verify(directory, check_fingerprint=False)
    assert not ok
    assert any("no longer performs" in p and "transform" in p for p in problems)
    assert any("--force" in p for p in problems)


def test_an_identity_transform_bundle_is_still_usable(tmp_path):
    """What the current trainer writes has to keep passing."""
    from admetus.bundle.load import retired_post_processing

    assert retired_post_processing({"transform": {"name": "identity"}}) == []
    assert retired_post_processing({"transform": None}) == []


# --------------------------------------------------------------------------
# Keeping the two dataset sources out of each other's models directories.
# --------------------------------------------------------------------------


def test_a_manifest_naming_a_source_directory_is_refused(tmp_path):
    """`install` removes the directory it is about to replace.

    The models roots sit beside each other today, so `openadmet` is not a directory
    under the TDC root -- but a key equal to a source name is a trap waiting for the
    first person who nests one, and the refusal costs nothing.
    """
    manifest = {"bundles": [{"endpoint": "openadmet", "archive": "openadmet.tar.gz"}]}
    with pytest.raises(NetworkError, match="keeps for itself"):
        mf.install(manifest, str(tmp_path), tmp_path / "m", tmp_path / "c")


def test_a_tdc_manifest_cannot_name_an_openadmet_endpoint(tmp_path):
    manifest = {"bundles": [{"endpoint": "logd", "archive": "logd.tar.gz"}]}
    with pytest.raises(NetworkError, match="not in this install's tdc registry"):
        mf.install(manifest, str(tmp_path), tmp_path / "m", tmp_path / "c")


def test_an_openadmet_manifest_cannot_name_a_tdc_endpoint(tmp_path):
    manifest = {"bundles": [{"endpoint": "dili", "archive": "dili.tar.gz"}]}
    with pytest.raises(NetworkError, match="not in this install's openadmet registry"):
        mf.install(
            manifest, str(tmp_path), tmp_path / "m", tmp_path / "c", source="openadmet"
        )


def test_a_manifest_that_names_another_source_is_refused_not_installed(tmp_path):
    """The manifest says what it is, and reading one as the other is a mistake.

    Without this, pulling under the wrong source refuses every bundle one at a time
    with a message about the registry, which describes a symptom rather than the
    cause.
    """
    (tmp_path / "models-manifest.json").write_text(
        json.dumps({"source": "openadmet", "bundles": []}), encoding="utf-8"
    )
    with pytest.raises(NetworkError, match="is a manifest for the 'openadmet' source"):
        mf.read_manifest(str(tmp_path), tmp_path)


def test_a_manifest_written_before_the_field_existed_reads_as_tdc(tmp_path):
    """The 29 published bundles must keep installing without a re-release."""
    (tmp_path / "models-manifest.json").write_text(
        json.dumps({"bundles": []}), encoding="utf-8"
    )
    manifest, _ = mf.read_manifest(str(tmp_path), tmp_path)
    assert manifest["bundles"] == []


def test_a_bundle_records_its_source_and_is_refused_in_the_other_root(tmp_path):
    """A bundle moved between roots is otherwise indistinguishable from a native one."""
    from admetus.bundle.load import bundle_source, verify

    models = tmp_path / "models"
    make_bundle(models, key="dili")
    meta = json.loads((models / "dili" / "bundle.json").read_text())
    assert bundle_source(meta) == "tdc"

    ok, _ = verify(models / "dili", check_fingerprint=False, expect_source="tdc")
    assert ok
    ok, problems = verify(models / "dili", check_fingerprint=False, expect_source="openadmet")
    assert not ok
    assert any("dataset source" in p for p in problems)


def test_a_bundle_contradicting_the_registry_is_refused(tmp_path):
    """Callers plan from the registry and read the bundle's values.

    `admetus endpoints --json` builds the output schema from the registry while the
    numbers come from the bundle, so a bundle advertising a column in log units and
    emitting a probability into it would install, verify and serve without anything
    noticing. The registry entry is the contract.
    """
    from admetus.bundle.load import verify

    models = tmp_path / "models"
    make_bundle(models, key="dili")
    path = models / "dili"

    ok, _ = verify(path, check_fingerprint=False, expect_source="tdc")
    assert ok

    meta = json.loads((path / "bundle.json").read_text())
    meta["endpoint"]["task"] = "regression"
    meta["endpoint"]["unit"] = "kelvin"
    (path / "bundle.json").write_text(json.dumps(meta), encoding="utf-8")

    ok, problems = verify(path, check_fingerprint=False, expect_source="tdc")
    assert not ok
    assert any("records task 'regression'" in p for p in problems)
    assert any("records unit 'kelvin'" in p for p in problems)


def test_the_prediction_path_itself_checks_the_source(tmp_path):
    """`load` used to apply no source check, relying on the keys being disjoint.

    They are, and a test in another file says so -- which is not the same as
    checking here, on the path that actually serves a prediction.
    """
    from admetus.bundle.load import load
    from admetus.errors import SpecMismatchError

    models = tmp_path / "models"
    make_bundle(models, key="dili")
    load.cache_clear()
    assert load(str(models / "dili"), check_fingerprint=False, expect_source="tdc")
    load.cache_clear()
    with pytest.raises(SpecMismatchError, match="dataset source"):
        load(str(models / "dili"), check_fingerprint=False, expect_source="openadmet")
    load.cache_clear()


def test_a_bundle_under_the_wrong_name_is_refused_everywhere_it_is_reached(tmp_path):
    """A bundle is addressed by its directory name, so that name is part of its identity.

    Dropping one endpoint's bundle into another's directory made
    `predict --endpoint <other>` return the first one's values and exit 0, and
    `evaluate` print that score under the other's name. `manifest.install` had
    always checked this after unpacking; nothing that *read* a bundle did.
    """
    from admetus.bundle.load import load, verify
    from admetus.errors import SpecMismatchError

    models = tmp_path / "models"
    make_bundle(models, key="dili")
    (models / "dili").rename(models / "ames")

    ok, problems = verify(models / "ames", check_fingerprint=False, expect_key="ames")
    assert not ok
    assert any("is for 'dili'" in p for p in problems)

    load.cache_clear()
    with pytest.raises(SpecMismatchError, match="sits in a directory named 'ames'"):
        load(str(models / "ames"), check_fingerprint=False)
    load.cache_clear()


def test_pull_replaces_a_misplaced_bundle_rather_than_calling_it_present(tmp_path):
    """`pull` is the command someone reaches for to repair a models directory.

    It used to verify the bundle on its own terms, find it sound, and report
    "already present" -- leaving the mix-up exactly where it was.
    """
    models = tmp_path / "models"
    out = tmp_path / "out"
    make_bundle(models, key="dili")
    manifest = mf.build(models, out)
    assert manifest["n_bundles"] == 1

    wrong = tmp_path / "wrong"
    make_bundle(wrong, key="dili")
    (wrong / "dili").rename(wrong / "ames")

    results = mf.install(manifest, str(out), wrong, tmp_path / "cache", keys=["dili"])
    assert results[0]["installed"] is True
    assert json.loads((wrong / "dili" / "bundle.json").read_text())["endpoint"]["key"] == "dili"


def test_every_path_that_reads_a_bundle_checks_the_directory_name(tmp_path):
    """Four commands reach a bundle by building `<models-dir>/<key>`.

    They were fixed one at a time -- predict, evaluate, pull -- and `train` was
    missed each round: it treated a directory holding another endpoint's bundle as
    "already trained" and skipped it, so the one command that would have replaced
    the mix-up preserved it. This asserts the check at the shared choke point rather
    than per command, so a fifth caller cannot be added without it.
    """
    from admetus.bundle.load import verify

    models = tmp_path / "models"
    make_bundle(models, key="dili")
    (models / "dili").rename(models / "ames")

    # Right name: fine. Wrong name: refused. Both of the callers' spellings.
    ok, _ = verify(models / "ames", check_fingerprint=False, expect_key="dili")
    assert not ok
    ok, problems = verify(models / "ames", check_fingerprint=False, expect_key="ames")
    assert not ok
    assert any("is for 'dili'" in p for p in problems)

    (models / "ames").rename(models / "dili")
    ok, _ = verify(models / "dili", check_fingerprint=False, expect_key="dili")
    assert ok, "a correctly placed bundle must still verify"
