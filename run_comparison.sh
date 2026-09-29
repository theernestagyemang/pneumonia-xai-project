#!/usr/bin/env bash
# Train ResNet50 and the DenseNet121 baseline with identical settings over
# three seeds. Extra arguments are forwarded to every run, for example:
#   ./run_comparison.sh --batch-size 16 --accum-steps 2
# Re-running continues interrupted runs and skips finished ones.
set -euo pipefail
PY="${PY:-python}"
RUNS_DIR="${RUNS_DIR:-outputs/runs}"

for seed in 0 1 2; do
  for arch in resnet50 densenet121; do
    run="${RUNS_DIR}/${arch}_seed${seed}"
    if [[ -f "$run/summary.json" ]]; then
      echo "Skipping finished run $run"
    elif [[ -f "$run/last.pt" ]]; then
      "$PY" train.py --arch "$arch" --seed "$seed" --runs-dir "$RUNS_DIR" --resume "$@"
    else
      "$PY" train.py --arch "$arch" --seed "$seed" --runs-dir "$RUNS_DIR" --overwrite "$@"
    fi
  done
done

"$PY" summarize_runs.py "$RUNS_DIR"
