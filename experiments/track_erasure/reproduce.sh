#!/bin/bash
# Reproduce experiments/track_erasure: three ways to erase the training track from pixel BTR's encoder, offline.
# usage: bash experiments/track_erasure/reproduce.sh tables|train
#   tables  the table of the README from the saved probes; seconds, no simulator
#   train   the seven arms, seeds 831 to 833, on the offline testbed, then the probes, then the table
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}

case ${1:-} in
  tables)
    $PY tools/run/erasure_screen_read.py --studies experiments/track_erasure/results
    ;;
  train)
    bash tools/run/erasure_screen.sh
    $PY tools/run/erasure_screen_read.py --output runs/studies/erasure_screen.json
    ;;
  *)
    sed -n '2,5p' "$0"; exit 2 ;;
esac
