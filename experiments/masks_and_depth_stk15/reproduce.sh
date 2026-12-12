#!/bin/bash
# Reproduce experiments/masks_and_depth_stk15: the tables of its README, from the saved per-start reports.
# usage: bash experiments/masks_and_depth_stk15/reproduce.sh tables
# The study's own scripts and models are not in this repository, so its closed loops cannot be run again here.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    E=experiments/masks_and_depth_stk15/results/eval
    $PY -m kartbridge.eval.report --base dino --runs dino=$E/dino_831_832 rgb=$E/rgb_831_832 \
        masks=$E/pseg_mix_831_832 depth_and_masks=$E/dapseg_mix_831_832
    ;;
  *)
    sed -n '2,4p' "$0"; exit 2 ;;
esac
