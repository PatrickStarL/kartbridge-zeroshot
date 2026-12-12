#!/bin/bash
# Reproduce experiments/generated_tracks: the procedural track generator and the scores of road models trained with it.
# usage: bash experiments/generated_tracks/reproduce.sh tables|generate|preview
#   tables    recompute the tables of the README from the saved results; a minute, no simulator
#   generate  v3 tracks pv3_00000..pv3_01011 into pystk2's track folder, then the load check (N=24 for a quick try)
#   preview   12 v3 tracks and their top views in runs/procgen/pv3_layouts.png
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    ;;
  generate)
    PYTHON="$PY" bash tools/run/procgen_batch.sh
    ;;
  preview)
    mkdir -p runs/procgen
    $PY -m kartbridge.procgen.v3 --n 12 --start 0 --prefix pv3 --preview runs/procgen/pv3_layouts.png
    ;;
  *)
    sed -n '2,6p' "$0"; exit 2 ;;
esac
