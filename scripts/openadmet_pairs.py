"""Pair OpenADMET endpoints with the TDC endpoints that measure the same thing.

Two datasets under one pipeline, not two pipelines. The test sets are different
compounds, so the columns can be read beside each other and **not** subtracted.

A pair is only printed when the unit and the metric both match. That rules out most
of the overlap, and the rules are listed here rather than left implicit, because the
tempting pairs are the ones that do not survive:

* **hERG.** OpenADMET has three (`herg_ic50`, `herg_ki`, `herg_permissive`), all
  regression on a pChEMBL scale. The TDC `herg` is a binary classification endpoint
  scored by ROC-AUC. An MAE and an AUROC are not two measurements of one quantity.
* **The CYP panels.** Same shape of mismatch: pIC50 regression here, classification
  AUPRC in the `cyp*_veith` datasets.
* **Plasma protein binding.** `ppb_human` is `log10(percent unbound)`; the TDC `ppbr`
  is percent *bound*, untransformed. The two are different scales of inverse
  quantities, and an MAE in one says nothing about an MAE in the other.
* **`caco2_papp_ba` and `caco2_papp_all`.** The first is the other transport
  direction, which the TDC `caco2` does not measure; the second is published on the
  linear scale while `caco2` is in log units.
* **MDCK** has no TDC counterpart at all.

What is left is two pairs. A short table that is honest beats a long one that is not.

Usage::

    python scripts/openadmet_pairs.py \\
        --openadmet-models <dir> --tdc-models models --official docs/official-protocol-report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, NamedTuple

# `benchmark_tables` is this script's sibling, not an installed module: the held-out
# selection rule lives there and must not be written twice, or the two tables could
# publish different sets of bundles from the same directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_tables import _format, eligible  # noqa: E402

from admetus.data.registry import OPENADMET, TDC, get_endpoint  # noqa: E402


class Pair(NamedTuple):
    """One OpenADMET endpoint and the TDC endpoint measuring the same quantity."""

    openadmet: str
    tdc: str
    note: str


#: Only where the unit and the metric match. See the module docstring for the pairs
#: that look obvious and are not.
PAIRS = (
    Pair("logd", "lipophilicity", "ChEMBL curation against the AstraZeneca dataset"),
    Pair("caco2_papp_ab", "caco2", "apical to basolateral, both in log10(cm/s)"),
)


def _held_out(models_dir: Path, source: str, key: str) -> dict[str, Any] | None:
    """The held-out record for one endpoint, or None when it is not publishable."""
    keep, _ = eligible(models_dir, source)
    meta = keep.get(key)
    if meta is None:
        return None
    return (meta.get("metrics") or {}).get("primary") or {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openadmet-models", type=Path, required=True)
    parser.add_argument("--tdc-models", type=Path, default=Path("models"))
    parser.add_argument(
        "--official", type=Path, default=Path("docs/official-protocol-report.json"),
        help="The TDC official-protocol report, for the leaderboard-comparable column.",
    )
    args = parser.parse_args()

    official: dict[str, Any] = {}
    if args.official.is_file():
        payload = json.loads(args.official.read_text(encoding="utf-8"))
        official = {r["endpoint"]: r for r in payload.get("results", [])}

    lines = [
        "| Property | OpenADMET endpoint | Held-out | TDC endpoint | Held-out | TDC official protocol |",
        "|---|---|---|---|---|---|",
    ]
    for pair in PAIRS:
        left = get_endpoint(pair.openadmet, OPENADMET)
        right = get_endpoint(pair.tdc, TDC)
        if left.metric != right.metric:
            raise SystemExit(
                f"{pair.openadmet} is scored by {left.metric} and {pair.tdc} by "
                f"{right.metric}; they do not belong in one row"
            )
        a = _held_out(args.openadmet_models, OPENADMET, pair.openadmet)
        b = _held_out(args.tdc_models, TDC, pair.tdc)
        entry = official.get(pair.tdc)
        lines.append(
            f"| {pair.note} | `{pair.openadmet}` | "
            f"{_format((a or {}).get('value'), left.metric)} "
            f"(n={(a or {}).get('n', '-')}) | "
            f"`{pair.tdc}` | "
            f"{_format((b or {}).get('value'), right.metric)} "
            f"(n={(b or {}).get('n', '-')}) | "
            + (
                f"{_format(entry['mean'], right.metric)} +/- {_format(entry['sd'], right.metric)} |"
                if entry else "- |"
            )
        )
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
