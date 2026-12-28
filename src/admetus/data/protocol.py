"""Shared completion rules for one official run and for merged shards."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

from admetus.data.benchmark import OFFICIAL_SEEDS
from admetus.data.registry import official_endpoints


def completed_seeds(result: dict[str, Any], seeds: Sequence[int]) -> bool:
    runs = result.get("seeds") or []
    return (
        not result.get("failures")
        and result.get("n_seeds") == len(seeds)
        and Counter(run.get("seed") for run in runs) == Counter(seeds)
        and all(isinstance(run.get("score"), (int, float)) and math.isfinite(run["score"]) for run in runs)
    )


def checked_result(result: dict[str, Any]) -> dict[str, Any]:
    """Downgrade stale comparability claims when reading saved reports."""
    if not result.get("comparable_with_leaderboard"):
        return result
    if not completed_seeds(result, OFFICIAL_SEEDS):
        reason = "the five official seeds did not each produce a finite score"
    elif not all(
        run.get("n_test_published") and run.get("n_test") == run["n_test_published"]
        for run in result["seeds"]
    ):
        reason = "some published test rows were not scored"
    else:
        return result
    return {**result, "comparable_with_leaderboard": False, "not_comparable_because": [reason]}


def report_status(
    results: list[dict[str, Any]], failed: list[dict[str, Any]], seeds: list[int],
) -> dict[str, bool]:
    """Check the requested work separately from coverage of the full protocol.

    Count actual seed identities so that a repeated run cannot stand in for a
    missing one. Scoring every published row is a separate, per-endpoint claim.
    """
    keys = [r["endpoint"] for r in results]
    ok = (
        bool(keys) and len(keys) == len(set(keys))
        and bool(seeds) and len(set(seeds)) == len(seeds)
        and not failed
        and all(completed_seeds(r, seeds) for r in results)
    )
    complete = ok and seeds == list(OFFICIAL_SEEDS) and set(keys) == {e.key for e in official_endpoints()}
    return {"ok": ok, "complete_protocol": complete}
