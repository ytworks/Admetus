"""``admetus models``: what is installed, and whether it is intact."""

from __future__ import annotations

from pathlib import Path

import click

from admetus.bundle.load import available, read_metadata, verify
from admetus.cli.options import (
    all_option,
    cache_root,
    default_models_dir,
    emit,
    endpoint_option,
    json_option,
    models_dir_option,
    run_guarded,
    setup_logging,
    source_of,
)
from admetus.data.registry import command_for, example_train_command, resolve_keys
from admetus.errors import EXIT_NO_MODEL, UsageError


@click.group("models")
def models_group() -> None:
    """Inspect and check the trained model bundles."""


@models_group.command("list")
@models_dir_option
@click.option("--verify", "do_verify", is_flag=True, help="Also check each bundle's integrity.")
@json_option
@click.pass_context
def list_command(ctx: click.Context, models_dir: Path | None, do_verify: bool, as_json: bool) -> None:
    """List the model bundles that are present.

    Works with no network: it reads the local directory only.
    """
    setup_logging(ctx)

    def body() -> None:
        directory = Path(models_dir or default_models_dir(source_of(ctx)))
        keys = available(directory)
        entries = []
        problems = 0
        for key in keys:
            path = directory / key
            meta = read_metadata(path)
            entry = {
                "endpoint": key,
                "created_at": meta.get("created_at"),
                "task": meta["endpoint"]["task"],
                "metric": meta["endpoint"]["metric"],
                "n_boosters": meta["model"]["n_boosters"],
                "n_features": meta["featurizer"]["n_features"],
                "feature_set": meta["featurizer"]["spec"]["feature_set"],
                "primary": (meta.get("metrics") or {}).get("primary"),
                "spec_sha256": meta["featurizer"]["spec_sha256"],
            }
            if do_verify:
                ok, found = verify(path, expect_source=source_of(ctx), expect_key=key)
                entry["verified"] = ok
                entry["problems"] = found
                problems += 0 if ok else 1
            entries.append(entry)

        if as_json:
            emit({
                "ok": problems == 0,
                "models_dir": str(directory),
                "n_models": len(entries),
                "n_problems": problems,
                "models": entries,
            })
        else:
            if not entries:
                click.echo(f"no model bundles in {directory}")
                click.echo(f"train one with: {example_train_command(source_of(ctx))}")
                raise SystemExit(EXIT_NO_MODEL)
            click.echo(f"{'endpoint':<22} {'metric':<9} {'score':<24} {'features':>9} {'set':<12} created")
            for entry in entries:
                primary = entry["primary"] or {}
                score = (
                    f"{primary.get('value', float('nan')):.4f} "
                    f"[{primary.get('ci_low', float('nan')):.4f}, {primary.get('ci_high', float('nan')):.4f}]"
                    if primary else "-"
                )
                mark = "" if not do_verify else ("  ok" if entry["verified"] else "  PROBLEM")
                click.echo(
                    f"{entry['endpoint']:<22} {entry['metric']:<9} {score:<24} "
                    f"{entry['n_features']:>9} {entry['feature_set']:<12} "
                    f"{str(entry['created_at'])[:10]}{mark}"
                )
            click.echo(f"\n{len(entries)} bundle(s) in {directory}")
        if problems:
            raise SystemExit(EXIT_NO_MODEL)

    run_guarded(body, as_json=as_json)


@models_group.command("show")
@endpoint_option
@all_option
@models_dir_option
@json_option
@click.pass_context
def show_command(
    ctx: click.Context, endpoints: tuple[str, ...], select_all: bool,
    models_dir: Path | None, as_json: bool,
) -> None:
    """Print a bundle's full record, including how it was trained and measured."""
    setup_logging(ctx)

    def body() -> None:
        source = source_of(ctx)
        directory = Path(models_dir or default_models_dir(source))
        selected = resolve_keys(endpoints, select_all, source)
        records = {e.key: read_metadata(directory / e.key) for e in selected}
        if as_json:
            emit({"ok": True, "models_dir": str(directory), "models": records})
        else:
            import json as _json

            click.echo(_json.dumps(records, indent=2, sort_keys=True, default=str))

    run_guarded(body, as_json=as_json)


@models_group.command("package")
@endpoint_option
@models_dir_option
@click.option(
    "--out", type=click.Path(path_type=Path), required=True,
    help="Where to write the archives and the manifest.",
)
@json_option
@click.pass_context
def package_command(
    ctx: click.Context, endpoints: tuple[str, ...], models_dir: Path | None,
    out: Path, as_json: bool,
) -> None:
    """Package local bundles for release, with a manifest.

    One reproducible '.tar.gz' per endpoint plus 'models-manifest.json', which
    carries the digest of every archive and of every file inside it. Upload the
    whole directory as the assets of a release; 'admetus models pull' reads it.

    A bundle that does not verify is refused rather than published.
    """
    setup_logging(ctx)

    def body() -> None:
        from admetus.bundle.manifest import build, manifest_file

        source = source_of(ctx)
        directory = Path(models_dir or default_models_dir(source))
        manifest = build(directory, Path(out), keys=list(endpoints) or None, source=source)
        if as_json:
            emit({"ok": True, "out": str(out), "manifest": manifest})
        else:
            total = sum(b["archive_bytes"] for b in manifest["bundles"])
            for entry in manifest["bundles"]:
                click.echo(f"{entry['endpoint']:<22} {entry['archive_bytes']:>10,} bytes  {entry['archive']}")
            click.echo(
                f"\n{manifest['n_bundles']} archive(s), {total:,} bytes, "
                f"and {manifest_file(source)} in {out}"
            )

    run_guarded(body, as_json=as_json)


@models_group.command("pull")
@endpoint_option
@all_option
@models_dir_option
@click.option(
    "--from", "source", default=None, metavar="URL_OR_PATH",
    help="Manifest to install from. Defaults to the release this version of admetus "
         "was built against, for sources that have one; required for sources that do not.",
)
@click.option("--overwrite", is_flag=True, help="Reinstall endpoints that already have a bundle.")
@json_option
@click.pass_context
def pull_command(
    ctx: click.Context, endpoints: tuple[str, ...], select_all: bool,
    models_dir: Path | None, source: str | None, overwrite: bool, as_json: bool,
) -> None:
    """Download published model bundles and install them.

    Every archive is checked against the digest the manifest records before it is
    unpacked, and the installed bundle then goes through the same verification the
    loader applies -- so a bundle built against a different feature space fails here
    rather than at prediction time.

    Sources differ in what they have to pull. Each one that has a release defaults to
    that release's tag -- not to the repository's "latest", which belongs to whichever
    release was published most recently and is not a property of a source. A source
    with no release yet has no default and asks for --from, which also installs a
    manifest built locally by 'models package'.
    """
    setup_logging(ctx)

    def body() -> None:
        from admetus.bundle.manifest import default_manifest_url, install, read_manifest

        if not endpoints and not select_all:
            raise UsageError("no endpoint selected; pass --endpoint KEY (repeatable) or --all")
        dataset_source = source_of(ctx)
        directory = Path(models_dir or default_models_dir(dataset_source))
        # Per source: the two manifests share this directory and a single fixed
        # cache name would have each overwrite the other's download.
        cache = cache_root() / "downloads" / dataset_source
        cache.mkdir(parents=True, exist_ok=True)
        where = source or default_manifest_url(dataset_source)
        if where is None:
            raise UsageError(
                f"the {dataset_source} models have no published release yet, so there is "
                "no default to pull from. Point --from at a manifest, or build one "
                f"locally with '{command_for(dataset_source)} models package'."
            )
        manifest, base = read_manifest(where, cache, source=dataset_source)
        results = install(
            manifest, base, directory, cache,
            keys=None if select_all else list(endpoints),
            overwrite=overwrite,
            source=dataset_source,
        )
        failed = [r for r in results if r.get("ok") is False]
        payload = {
            "ok": not failed,
            # `source` means the dataset source everywhere else on the wire -- the
            # manifest's own field, the bundle record's, `endpoints --json`'s. This
            # is the location pulled from, so it is not called that.
            "manifest": where,
            "source": dataset_source,
            "models_dir": str(directory),
            "manifest_created_at": manifest.get("created_at"),
            "n_installed": sum(1 for r in results if r["installed"]),
            "results": results,
        }
        if as_json:
            emit(payload)
        else:
            for entry in results:
                click.echo(f"{entry['endpoint']:<22} {entry['reason']}")
            click.echo(f"\n{payload['n_installed']} bundle(s) installed into {directory}")
        if failed:
            raise SystemExit(EXIT_NO_MODEL)

    run_guarded(body, as_json=as_json)


__all__ = ["models_group"]
