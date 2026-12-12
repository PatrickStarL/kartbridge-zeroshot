#!/bin/bash
# Reproduce experiments/mario_kart_wii: STK-trained methods scored zero-shot in Mario Kart Wii.
# usage: bash experiments/mario_kart_wii/reproduce.sh tables|drive
#   tables  recompute the table of the README from the saved starts and races; a minute, no game
#   drive   every method with the tracked checkpoints (the final four, the main method, the varied four), the
#           races of the final four and of the main method, the baselines and the CPU karts' route; needs MKW_ROOT,
#           a copy of the game and Dolphin (docs/mario_kart_wii.md)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}
R=experiments/mario_kart_wii/results
C=$R/comparison

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    $PY tools/mkw/report.py summary --reports $C --races $R/race --base final \
        --runs final=$C/final contract=$C/contract varied=$C/varied oracle=$C/oracle btr253=$C/btr253 btr3=$C/btr3 \
        minimap_graph=$C/minimap_graph straight=$C/straight random=$C/random
    $PY tools/mkw/report.py race --report $R/race/race_rescue_contract.json --vs $R/race/vs_final.json $R/race/vs_cpu_times.json
    ;;
  drive)
    : "${MKW_ROOT:?set MKW_ROOT to the Mario Kart Wii folder (docs/mario_kart_wii.md)}"
    bash tools/mkw/chain.sh smoke
    for models in final contract varied; do MKW_MODELS=$models bash tools/mkw/chain.sh zero_shot; done
    MKW_MODELS=contract bash tools/mkw/chain.sh race_rescue
    bash tools/mkw/chain.sh references baselines minimap_graph races routes oracle summary
    ;;
  *)
    sed -n '2,7p' "$0"; exit 2 ;;
esac
