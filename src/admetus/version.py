"""Single source of truth for the package version."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

#: Schema version of the machine-readable JSON documents the CLI emits
#: (``endpoints --json``, ``--report``, ``doctor --json``). Bump it whenever a
#: field is removed or changes meaning, so automated callers can refuse politely.
#:
#: 2: a second dataset source. `models pull --json` changed the meaning of
#: ``source`` -- it was the ``--from`` location and is now the dataset source, with
#: the location moved to ``manifest`` -- which is a field changing meaning and so
#: exactly what this number is for. The additions beside it (``source``, ``target``
#: and ``endpoint_type`` on ``endpoints --json`` and on the bundle record) would not
#: have warranted a bump on their own, since a caller reading by key is unaffected.
#:
#: Nothing refuses a document for carrying an older number: bundles record it and no
#: loader compares it, so the 29 + 46 published bundles are unaffected.
SCHEMA_VERSION = 2


def get_version() -> str:
    """Return the installed package version, or a marker when running from a source tree."""
    try:
        return _version("admetus")
    except PackageNotFoundError:  # pragma: no cover - only hit without an install
        return "0.0.0+unknown"


__all__ = ["SCHEMA_VERSION", "get_version"]
