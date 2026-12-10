"""The OpenADMET registry, and the rules that keep it apart from the TDC one.

The separation between the two sources is not one mechanism but several, and each
of them is only load-bearing while the others hold. These are the assertions that
say so out loud rather than leaving it to be rediscovered.
"""

from __future__ import annotations

import re

import pytest

from admetus.bundle.manifest import RESERVED_NAMES, manifest_file
from admetus.data.registry import (
    OPENADMET,
    REGISTRY_FILES,
    TDC,
    all_endpoints,
    command_for,
    example_train_command,
    get_endpoint,
    load_registry,
)
from admetus.errors import UsageError

DIGEST = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture(scope="module")
def openadmet():
    return all_endpoints(OPENADMET)


def test_the_registry_loads_and_is_not_empty(openadmet):
    assert len(openadmet) == 46


def test_every_endpoint_carries_a_pin(openadmet):
    """A deposition with no digest is a deposition nothing would notice changing."""
    unpinned = [e.key for e in openadmet if not e.sha256]
    assert unpinned == []
    assert all(DIGEST.match(e.sha256) for e in openadmet)


def test_every_endpoint_names_a_datafile_and_no_dataverse_id(openadmet):
    """The two sources carry their bytes differently, and must not claim both."""
    assert all(e.datafile is not None for e in openadmet)
    assert all(e.dataverse_id is None for e in openadmet)
    assert all(e.source == OPENADMET for e in openadmet)


def test_every_url_is_pinned_to_one_commit(openadmet):
    """One commit for the whole registry.

    The parquet files are committed blobs, so the commit is what makes the bytes
    immutable. A registry that pinned different commits per file could not say which
    snapshot of the catalogue it describes.
    """
    commits = {e.datafile.url.split("/")[5] for e in openadmet}
    assert len(commits) == 1
    assert re.match(r"^[0-9a-f]{40}$", commits.pop())


def test_the_two_registries_share_no_endpoint_key():
    """The assertion the whole separation rests on.

    An endpoint key is the bundle's directory name, the tuning study's name, and the
    prediction column's stem all at once. Two sources sharing a key would collide in
    all three, and the collision would be silent in the one that matters most: the
    CSV header, where a column called `herg` would mean a different measurement than
    the caller expects.
    """
    shared = {e.key for e in all_endpoints(TDC)} & {e.key for e in all_endpoints(OPENADMET)}
    assert shared == set()


def test_no_endpoint_key_is_a_name_the_project_keeps_for_itself():
    """A key equal to a reserved directory name would have the installer delete it."""
    for source in REGISTRY_FILES:
        assert {e.key for e in all_endpoints(source)} & RESERVED_NAMES == set()


def test_each_endpoint_has_its_own_deposition(openadmet):
    """One file to one endpoint, which is what the catalogue actually publishes.

    Pinned because the `DatasetFile` indirection would also allow sharing, and a
    reader could reasonably assume it is being used for that. It is not: the
    separation exists because these filenames and URLs are not derivable from the
    key. If a future deposition is shared, this fails and the digest check below
    becomes the thing to keep.
    """
    names = [e.dataset_filename for e in openadmet]
    assert len(set(names)) == len(names)

    # Should two endpoints ever share a file, they must agree about its bytes.
    by_file: dict[str, set[str]] = {}
    for endpoint in openadmet:
        by_file.setdefault(endpoint.dataset_filename, set()).add(endpoint.sha256)
    assert all(len(digests) == 1 for digests in by_file.values())


def test_every_endpoint_reads_as_parquet(openadmet):
    assert {e.dataset_format for e in openadmet} == {"parquet"}


def test_every_endpoint_declares_its_structure_and_identifier_columns(openadmet):
    """The depositions use names no TDC file does.

    Without the declaration the identifier falls back to the row index, and
    `fold_signature` -- and through it every tuning study name -- would depend on
    file order rather than on which rows a fold holds.
    """
    assert all(e.datafile.smiles_column for e in openadmet)
    assert all(e.datafile.id_column for e in openadmet)


def test_no_endpoint_declares_a_transform_or_a_range(openadmet):
    """The published values are already on a log scale where they are logs at all.

    Choosing a transform is a measurement, not a preference, and none has been made.
    """
    assert all(e.transform is None for e in openadmet)
    assert all(e.output_range is None for e in openadmet)
    assert all(e.standardize == () for e in openadmet)


def test_every_endpoint_gets_the_same_feature_space(openadmet):
    """A second feature space would make `spec_groups` featurize every molecule twice."""
    base = all_endpoints(TDC)[0].featurizer_spec()
    assert all(e.featurizer_spec().spec_sha256 == base.spec_sha256 for e in openadmet)


def test_target_and_endpoint_type_are_declared(openadmet):
    """Declared, not verified -- and recorded as declared.

    69 of the 78 depositions carry none of the identity columns the upstream
    guidelines require, so there is nothing in the data to check these against.
    """
    assert all(e.target for e in openadmet)
    assert all(e.endpoint_type for e in openadmet)


def test_an_unknown_source_is_refused_rather_than_guessed():
    with pytest.raises(UsageError, match="unknown dataset source"):
        load_registry("not_a_source")


def test_an_unknown_key_names_a_command_that_can_reach_its_registry():
    """A remediation that names a command which cannot work is worse than silence."""
    with pytest.raises(UsageError, match="admetus openadmet endpoints"):
        get_endpoint("dili", OPENADMET)
    with pytest.raises(UsageError, match="admetus endpoints"):
        get_endpoint("logd", TDC)


def test_the_example_train_command_names_a_key_its_source_actually_has():
    for source in REGISTRY_FILES:
        command = example_train_command(source)
        key = command.rsplit(" ", 1)[-1]
        assert command.startswith(command_for(source) + " train ")
        assert key in load_registry(source)


def test_each_source_has_its_own_manifest_filename():
    """One fixed name would have the two overwrite each other in the download cache."""
    names = {manifest_file(s) for s in REGISTRY_FILES}
    assert len(names) == len(REGISTRY_FILES)


def test_every_release_url_is_pinned_to_a_tag_not_to_latest():
    """`latest` belongs to the repository, not to a source.

    With two release tracks, whichever is published most recently takes `latest`.
    Publishing the OpenADMET bundles moved it off the TDC release and made
    `admetus models pull` 404 until the flag was put back by hand. A tag cannot
    drift that way.
    """
    from admetus.bundle.manifest import RELEASE_TAGS, default_manifest_url

    for source, tag in RELEASE_TAGS.items():
        url = default_manifest_url(source)
        assert url is not None
        assert f"/releases/download/{tag}/" in url
        assert "/releases/latest/" not in url


def test_each_source_pulls_a_manifest_of_its_own_name():
    """Two tracks in one repository cannot share an asset filename."""
    from admetus.bundle.manifest import RELEASE_TAGS, default_manifest_url

    names = {default_manifest_url(s).rsplit("/", 1)[-1] for s in RELEASE_TAGS}
    assert len(names) == len(RELEASE_TAGS)


def test_a_source_with_no_release_has_no_default_to_pull_from():
    """Defaulting to the TDC release URL would fetch the wrong manifest and refuse it.

    That is a confusing network failure in place of a plain "not yet", and the
    message refusing a cross-source manifest names `models pull`, so the command has
    to exist and has to fail honestly when there is nothing to pull.
    """
    from admetus.bundle.manifest import RELEASED_SOURCES, default_manifest_url

    assert default_manifest_url(TDC)
    for source in REGISTRY_FILES:
        if source not in RELEASED_SOURCES:
            assert default_manifest_url(source) is None


def test_every_command_a_refusal_names_exists():
    """PROGRESS.md: remediation strings must name commands that exist.

    Pointing an automated caller at a missing command is worse than saying nothing.
    """
    from admetus.cli.main import cli

    for source in REGISTRY_FILES:
        group = cli if source == TDC else cli.commands[source]
        words = command_for(source).split()[1:]  # drop "admetus"
        assert "models" in group.commands
        assert "pull" in group.commands["models"].commands
        assert "endpoints" in group.commands
        assert "train" in group.commands
        assert words == ([] if source == TDC else [source])


def test_the_openadmet_group_offers_exactly_what_it_claims():
    """The allowlist is read at import, so a renamed subcommand is an import error.

    Nothing tested the group's shape, which meant the allowlist could drift from the
    commands it names without anything saying so until a user typed one.
    """
    from admetus.cli.cmd_openadmet import OPENADMET_MODEL_COMMANDS, openadmet_group
    from admetus.cli.main import cli

    assert set(openadmet_group.commands) == {
        "endpoints", "data", "train", "evaluate", "predict", "models", "benchmark",
    }
    assert set(openadmet_group.commands["models"].commands) == set(OPENADMET_MODEL_COMMANDS)
    # The same command objects as the top level, not copies: one implementation.
    for name in ("predict", "train", "evaluate", "endpoints", "data"):
        assert openadmet_group.commands[name] is cli.commands[name]
    for name in OPENADMET_MODEL_COMMANDS:
        assert openadmet_group.commands["models"].commands[name] is (
            cli.commands["models"].commands[name]
        )


def test_doctor_reports_every_source_for_both_models_and_data():
    """A report answering "where are the models" for both sources and "where is the
    data" for one is a report someone will read as covering both."""
    import json as _json

    from click.testing import CliRunner

    from admetus.cli.main import cli

    result = CliRunner().invoke(cli, ["doctor", "--json"])
    payload = _json.loads(result.output)
    expected = {s for s in REGISTRY_FILES if s != TDC}
    assert set(payload["models"]["other_sources"]) == expected
    assert set(payload["data"]["other_sources"]) == expected


def test_a_registry_declaring_another_schema_version_is_refused(tmp_path, monkeypatch):
    """A declaration nobody reads is worse than no declaration: it reads as a guarantee.

    Both registries have carried `schema_version` since the first one was written and
    nothing ever compared it, so it could have said anything.
    """
    from admetus.data import registry as reg

    assert reg.REGISTRY_SCHEMA_VERSION == 1
    text = (
        "schema_version: 99\nsource: openadmet\ndatasets: []\nendpoints: []\n"
    )

    class Fake:
        def joinpath(self, name):
            path = tmp_path / name
            path.write_text(text, encoding="utf-8")
            return path

    monkeypatch.setattr(reg.resources, "files", lambda _: Fake())
    reg.load_registry.cache_clear()
    try:
        with pytest.raises(UsageError, match="declares schema_version 99"):
            reg.load_registry(OPENADMET)
    finally:
        reg.load_registry.cache_clear()


def test_a_registry_whose_declared_source_disagrees_is_refused(tmp_path, monkeypatch):
    """A mis-mapped REGISTRY_FILES would load one registry under the other's name."""
    from admetus.data import registry as reg

    text = "schema_version: 1\nsource: tdc\ndatasets: []\nendpoints: []\n"

    class Fake:
        def joinpath(self, name):
            path = tmp_path / name
            path.write_text(text, encoding="utf-8")
            return path

    monkeypatch.setattr(reg.resources, "files", lambda _: Fake())
    reg.load_registry.cache_clear()
    try:
        with pytest.raises(UsageError, match="declares source 'tdc'"):
            reg.load_registry(OPENADMET)
    finally:
        reg.load_registry.cache_clear()


def test_help_that_points_somewhere_points_at_something_real():
    """Both of these pointers went stale once, and nothing noticed.

    `--models-dir` said "see the environment variables in the command group's help"
    while the root help listed none of them, and `--from` kept describing the
    "latest release" after the default was pinned to a tag. A pointer is a promise
    about another piece of text, so it has to be checked against that text.
    """
    from click.testing import CliRunner

    from admetus.cli.main import cli
    from admetus.cli.options import ENV_DATA_DIR, ENV_MODELS_DIR

    runner = CliRunner()
    root = runner.invoke(cli, ["--help"]).output
    for name in (ENV_MODELS_DIR, ENV_DATA_DIR, "ADMETUS_CACHE_DIR", "ADMETUS_JOBS"):
        assert name in root, f"{name} is not in the help --models-dir sends people to"
    for source in REGISTRY_FILES:
        if source == TDC:
            continue
        assert f"ADMETUS_{source.upper()}_MODELS_DIR" in root

    # The flag help may only name a command that exists and actually carries them.
    flag_help = runner.invoke(cli, ["predict", "--help"]).output
    assert "admetus --help" in flag_help

    # And no help text may describe a convention the code no longer follows.
    pull_help = runner.invoke(cli, ["models", "pull", "--help"]).output
    assert "latest release" not in pull_help


def test_the_default_manifest_url_matches_what_the_help_promises():
    """The help says "the release this version was built against"; check it is a tag."""
    from admetus.bundle.manifest import RELEASE_TAGS, default_manifest_url

    for source, tag in RELEASE_TAGS.items():
        assert f"/releases/download/{tag}/" in default_manifest_url(source)
