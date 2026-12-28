"""Measure the four prediction workloads in docs/benchmark.md on macOS or Linux.

Run from the repository root with the published bundles and pinned data installed.
ps reports RSS in KiB. Sampling the process tree counts shared pages in every
process that maps them and can miss short peaks.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from admetus.data import loader, registry

SMALL = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"]
INTERVAL = 0.05


def rss_kib(pid: int) -> tuple[int, int]:
    listing = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True)
    processes = [tuple(map(int, row.split())) for row in listing.splitlines() if row.strip()]
    children: dict[int, list[int]] = {}
    rss = {}
    for process, parent, size in processes:
        children.setdefault(parent, []).append(process)
        rss[process] = size
    tree = [pid]
    for process in tree:
        tree.extend(children.get(process, []))
    return rss.get(pid, 0), sum(rss[p] for p in tree if p in rss)


def measure(directory: Path, molecules: list[str], all_models: bool) -> dict:
    source = directory / "input.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles"])
        writer.writerows([s] for s in molecules)
    selector = ["--all"] if all_models else ["--endpoint", "dili"]
    report = directory / "report.json"
    command = [
        sys.executable, "-m", "admetus", "--log-level", "debug", "predict", *selector,
        "--models-dir", "models", "-i", str(source), "-o", str(directory / "out.csv"), "--report", str(report),
    ]
    env = dict(os.environ)
    env.pop("ADMETUS_JOBS", None)
    peak_parent = peak_tree = 0
    with (directory / "stderr").open("w+") as log:
        start = time.perf_counter()
        with subprocess.Popen(command, stderr=log, env=env) as process:
            while process.poll() is None:
                parent, tree = rss_kib(process.pid)
                peak_parent = max(parent, peak_parent)
                peak_tree = max(tree, peak_tree)
                try:
                    process.wait(timeout=INTERVAL)
                except subprocess.TimeoutExpired:
                    continue
            elapsed = time.perf_counter() - start
            log.seek(0)
            messages = log.read()
            if process.returncode:
                raise RuntimeError(messages)
    record = json.loads(report.read_text())
    if len(record["endpoints"]) != (len(registry.all_endpoints()) if all_models else 1):
        raise ValueError("install all published models before timing --all")
    return {
        "rows": len(molecules), "endpoints": len(record["endpoints"]),
        "failed": record["molecules"]["n_failed"], "seconds": round(elapsed, 3),
        "workers": sum(map(int, re.findall(r"started (\d+) worker process", messages))),
        "peak_parent_mib": round(peak_parent / 1024), "peak_tree_mib": round(peak_tree / 1024),
    }


def main():
    data = Path("data/raw")
    ames = loader.load(registry.get_endpoint("ames"), data).smiles[:1000]
    aqsol = loader.load(registry.get_endpoint("solubility"), data).smiles
    rss_kib(os.getpid())
    with tempfile.TemporaryDirectory() as temp:
        for molecules, all_models in [(SMALL, True), (ames, True), (aqsol, True), (ames, False)]:
            print(json.dumps(measure(Path(temp), molecules, all_models)), flush=True)


if __name__ == "__main__":
    main()
