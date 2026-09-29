"""Summarise best validation AUROC per architecture across seeds.

Reads ``summary.json`` from every run directory. Validation numbers are for
checking training only; the architecture comparison reported in the thesis
is made on the held out test set during evaluation.

Usage::

    python summarize_runs.py outputs/runs
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs_dir", nargs="?", default="outputs/runs")
    args = parser.parse_args()

    by_arch: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.runs_dir, "*", "summary.json"))):
        with open(path, encoding="utf-8") as handle:
            summary = json.load(handle)
        if summary["args"].get("max_batches") is not None:
            continue  # skip smoke tests
        by_arch[summary["arch"]].append(summary)

    print(f"{'arch':<12} {'n':>2} {'val AUROC mean':>15} {'sd':>7} {'best epochs':>14} {'seeds'}")
    for arch, runs in sorted(by_arch.items()):
        aurocs = [r["best_val_auroc"] for r in runs]
        sd = statistics.stdev(aurocs) if len(aurocs) > 1 else float("nan")
        epochs = ",".join(str(r["best_epoch"]) for r in runs)
        seeds = ",".join(str(r["seed"]) for r in runs)
        print(f"{arch:<12} {len(runs):>2} {statistics.mean(aurocs):>15.4f} {sd:>7.4f} {epochs:>14} {seeds}")


if __name__ == "__main__":
    main()
