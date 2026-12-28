"""Stage bundles on the target filesystem and restore the old copy if promotion fails."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from admetus.errors import ModelError
from admetus.logging import get_logger

log = get_logger("bundle.replace")


@contextmanager
def stage_bundle(target: Path, suffix: str) -> Iterator[Path]:
    """Clean up incomplete writes and extractions, including verification failures."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.", suffix=suffix) as work:
        staging = Path(work) / target.name
        staging.mkdir()
        yield staging


def replace_bundle(staging: Path, target: Path) -> None:
    """Promote a finished bundle, keeping the old directory until promotion succeeds.

    Readers can see a brief gap between renames. A hard stop in that gap leaves
    the old copy in the backup, which the next replacement restores first.
    """
    from admetus.bundle.load import load

    backup = target.with_name(f".{target.name}.backup")
    if backup.exists() and not target.exists():
        backup.replace(target)
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise ModelError(f"cannot replace {target}: expected a bundle directory")
    if backup.exists():
        # A previous promotion completed but cleanup was interrupted.
        shutil.rmtree(backup)
    try:
        if target.exists():
            target.replace(backup)
        staging.replace(target)
    except BaseException:
        # Restore on Ctrl-C as well as on filesystem errors. If even this rename
        # fails, keep the backup outside the temporary directory for recovery.
        if backup.exists() and not target.exists():
            try:
                backup.replace(target)
            except OSError as exc:
                raise ModelError(f"could not restore {target}: the original is at {backup}: {exc}") from exc
        raise

    load.cache_clear()
    if backup.exists():
        try:
            shutil.rmtree(backup)
        except OSError as exc:
            log.warning("installed %s but could not remove its backup %s: %s", target, backup, exc)
