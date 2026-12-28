"""Compare training choices without changing the production model directory.

Run with the train extra installed. Rerunning the same command resumes at the
first unfinished seed in each arm. Keep the work directory private to one run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

from admetus.chem.featurizer import golden_fingerprint
from admetus.data.benchmark import ARCHIVE_SHA256, OFFICIAL_SEEDS, load_official_split
from admetus.data.registry import Endpoint, official_endpoints
from admetus.train import comparison as experiment
from admetus.train import tuning


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def settings() -> dict:
    return {
        "archive_sha256": ARCHIVE_SHA256, "seeds": list(OFFICIAL_SEEDS),
        "folds": experiment.FOLDS, "seconds_per_fold": experiment.BUDGET, "threads": 1,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "rdkit", "lightgbm",
                                             "optuna", "optuna-integration")},
        "implementation": {
            m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (experiment, tuning, tuning.cv, experiment.splits, experiment.transforms, experiment.metrics)
        },
    }


def compare(endpoint: Endpoint, directory: Path, output: Path) -> dict:
    split = load_official_split(endpoint, directory)
    prepared = experiment.prepare(endpoint, split)
    spec = endpoint.featurizer_spec()
    root = output / endpoint.key
    info = {
        "endpoint": endpoint.key, "metric": endpoint.metric, "n_test_published": split.n_test,
        "n_train_val_published": split.n_train_val, "n_train_unparsed": split.n_train_val - prepared.train.shape[0],
        "n_test_unparsed": split.n_test - len(prepared.test_positions),
        "test_positions_sha256": hashlib.sha256(prepared.test_positions.tobytes()).hexdigest(),
        "golden_fingerprint": golden_fingerprint(spec), "spec_sha256": spec.spec_sha256,
        "arms": list(prepared.arms),
    }
    manifest = root / "setup.json"
    check_or_create(manifest, info)
    run_id = hashlib.sha256((output / "settings.json").read_bytes() + manifest.read_bytes()).hexdigest()
    runs = {name: [] for name in prepared.arms}
    for seed in OFFICIAL_SEEDS:
        for name in prepared.arms:
            path = root / name / f"seed-{seed}.json"
            if path.is_file():
                record = read_checkpoint(path, run_id, name, seed)
            else:
                started = time.monotonic()
                record = experiment.run_seed(endpoint, prepared, name, seed)
                record["seconds"] = round(time.monotonic() - started, 2)
                write_json(path, {"run_id": run_id, "arm": name, **record})
                print(f"{endpoint.key} {name} seed {seed} completed", flush=True)
            runs[name].append(record)
    return {**info, "arms": summarize_trials(endpoint, runs, split.n_test)}


def summarize_trials(endpoint: Endpoint, runs: dict[str, list[dict]], n_test: int) -> dict:
    """Withhold the comparison if either arm had to fit without a single trial."""
    arms = experiment.summarize(endpoint, runs, n_test)
    for arm in arms.values():
        folds = [fold for run in arm["runs"] for fold in run["folds"]]
        arm["rebuilds"] = sum(f["tuner_failed"] for f in folds)
        arm["untuned_folds"] = sum(f["trials"] == 0 for f in folds)
    for name, arm in arms.items():
        if name != "reference" and (arm["untuned_folds"] or arms["reference"]["untuned_folds"]):
            arm["recommend"] = False
    return arms


def check_or_create(path: Path, content: dict) -> None:
    if not path.exists():
        if any(path.parent.rglob("seed-*.json")):
            raise ValueError(f"{path} is missing beside existing checkpoints. Use a new --work-dir.")
        write_json(path, content)
    elif json.loads(path.read_text()) != content:
        raise ValueError(f"{path} differs from this run. Use a new --work-dir.")


def read_checkpoint(path: Path, run_id: str, arm: str, seed: int) -> dict:
    record = json.loads(path.read_text())
    if (record.pop("run_id", None), record.pop("arm", None), record.get("seed")) != (run_id, arm, seed):
        raise ValueError(f"{path} does not match this experiment, arm and seed")
    return record


def secondary_scores(results: list[dict]) -> list[str]:
    """Keep secondary metrics visible without using them to choose a candidate."""
    lines = []
    for row in results:
        reference = row["arms"]["reference"]["runs"]
        for name, summary in row["arms"].items():
            if name not in ("binary_logloss", "log10_safe"):
                continue
            for metric in reference[0]["scores"]:
                if metric == row["metric"]:
                    continue
                before = [r["scores"][metric] for r in reference]
                after = [r["scores"][metric] for r in summary["runs"]]
                if None in before or None in after:
                    values = "— | — | —"
                else:
                    values = f"{fmean(before):.5f} | {fmean(after):.5f} | {fmean(after) - fmean(before):+.5f}"
                lines.append(f'| {row["endpoint"]} | {name} | {metric} | {values} |')
    if not lines:
        return []
    return [
        "", "## Secondary metrics for the transform and stopping experiments", "",
        "Arithmetic means of the five raw scores. Lower MAE and RMSE are better.",
        "Higher AUROC and AUPRC are better. AUPRC uses average precision.", "",
        "| Endpoint | Arm | Metric | Reference | Candidate | Difference |",
        "|---|---|---|---|---|---|", *lines,
    ]


def table(results: list[dict]) -> str:
    lines = [
        "# Official split experiments", "",
        "Five seeds per arm. Mean and population SD use TDC rounding. Differences are raw candidate",
        "minus reference. A smaller MAE is better. Violations count negative PK predictions",
        "or PPBR predictions outside 0–100% across all seeds.",
        "Rows show the test count per seed. A candidate needs full coverage, a better mean and at least",
        "four wins. PK candidates also need zero negative predictions. Rebuilds count folds where",
        "the tuner could not directly return a booster. An untuned fallback blocks a recommendation.", "",
        "| Endpoint | Arm | Metric | Mean ± SD | Mean difference | Wins | Rows | Violations | Rebuilds | Recommend |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in results:
        for name, summary in row["arms"].items():
            runs = summary["runs"]
            bounds = [r["negative"] if r["negative"] is not None else r["outside_percent"] for r in runs]
            violations = str(sum(bounds)) if bounds[0] is not None else "—"
            rebuilds = summary["rebuilds"]
            change = f'{summary["mean_delta"]:+.5f}' if "mean_delta" in summary else "—"
            recommendation = ("yes" if summary["recommend"] else "no") if "recommend" in summary else "baseline"
            lines.append(
                f'| {row["endpoint"]} | {name} | {row["metric"]} | {summary["mean"]:.3f} ± {summary["sd"]:.3f} '
                f'| {change} | {summary.get("wins", "—")} | {runs[0]["n_test"]}/{row["n_test_published"]} '
                f'| {violations} | {rebuilds} | {recommendation} |'
            )
    lines.extend(["", "## Paired differences by seed", "",
                  "| Endpoint | Arm | 1 | 2 | 3 | 4 | 5 |", "|---|---|---|---|---|---|---|"])
    for row in results:
        for name, summary in row["arms"].items():
            if "deltas" in summary:
                values = " | ".join(f"{x:+.5f}" for x in summary["deltas"])
                lines.append(f'| {row["endpoint"]} | {name} | {values} |')
    lines.extend(secondary_scores(results))
    deduplicated = [row for row in results if "deduplicate" in row["arms"]]
    if deduplicated:
        lines.extend([
            "", "## Training rows after grouping by canonical SMILES", "",
            "Merged counts rows absorbed into a retained representative. Conflicts counts all rows",
            "discarded from binary groups with inconsistent labels. Test rows are unchanged.", "",
            "| Endpoint | Reference | Merged | Conflicts | Retained |", "|---|---|---|---|---|",
        ])
        for row in deduplicated:
            total = row["arms"]["reference"]["runs"][0]["n_train"]
            run = row["arms"]["deduplicate"]["runs"][0]
            lines.append(
                f'| {row["endpoint"]} | {total} | {run["merged_rows"]} '
                f'| {run["conflicting_rows_removed"]} | {run["n_train"]} |'
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    registry = {e.key: e for e in official_endpoints()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, help="Print Markdown from a completed report without training.")
    parser.add_argument("--endpoint", action="append", choices=list(registry))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--work-dir", type=Path, default=Path("build/training-comparison"))
    parser.add_argument("--workers", type=int, default=1, help="Parallel endpoints, one LightGBM thread each.")
    args = parser.parse_args()
    if args.render:
        report = json.loads(args.render.read_text())
        if not report["complete"] or report["failed"]:
            parser.error("cannot render an unfinished comparison as a completed report")
        print(table(report["results"]), end="")
        return 0
    if args.workers < 1:
        parser.error("--workers must be positive")
    keys = list(dict.fromkeys(args.endpoint or registry))
    output = args.work_dir
    config = {**settings(), "endpoints": keys, "workers": args.workers}
    check_or_create(output / "settings.json", config)
    results, failures = {}, {}
    context = multiprocessing.get_context("spawn")
    # Bound worker lifetime to a single endpoint so the largest matrices are released.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, max_tasks_per_child=1) as executor:
        futures = {
            executor.submit(compare, registry[k], args.data_dir, output): k
            for k in keys
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                results[key] = future.result()
            except Exception as error:  # isolate endpoint failures and keep the evidence for a restart
                failures[key] = f"{type(error).__name__}: {error}"
                print(f"{key} failed: {failures[key]}", file=sys.stderr, flush=True)
            ordered = [results[k] for k in keys if k in results]
            payload = {
                "settings": config, "complete": len(results) == len(keys),
                "failed": failures, "results": ordered,
            }
            write_json(output / "report.json", payload)
            (output / "comparison.md").write_text(table(ordered))
    return 1 if failures else 0


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.exit(main())
