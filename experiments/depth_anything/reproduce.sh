#!/bin/bash
# Reproduce experiments/depth_anything: Depth Anything V2 Small's depth as the road model's input.
# usage: bash experiments/depth_anything/reproduce.sh tables|train|evaluate|mkw
#   tables    recompute the tables of the README from the saved results; a minute, no simulator
#   train     the depth of every log the recipes read, then seeds 831 and 832 of each recipe
#   evaluate  the 30 unseen tracks under both off-road rules for each row
#   mkw       Mario Kart Wii, the comparison protocol, for each row (MKW_ROOT, docs/mario_kart_wii.md)
# Every step but tables needs transformers, an optional extra of uv.lock; PY installs it.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run --extra transformers python}
ROWS="depth_anything dinov2_depth_anything"

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    ;;
  train)
    $PY tools/run/depth_logs.py --recipe configs/road_depth_anything.yaml --output runs/data/contract_depth
    for row in $ROWS; do
      for seed in 831 832; do
        $PY -m kartbridge.models.road_model --recipe configs/road_$row.yaml --seed $seed \
            --output runs/road_models/$row/seed$seed.pt
      done
    done
    ;;
  evaluate)
    for row in $ROWS; do
      for rule in main beside; do
        out=runs/eval/$row; [ $rule = beside ] && out=runs/eval/${row}_2s
        $PY -m kartbridge.eval.unseen pipeline --offroad-seconds $rule --output $out -- \
            --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt \
            --road-model runs/road_models/$row/seed831.pt runs/road_models/$row/seed832.pt \
            --mirror --odometry checkpoints/odometry_pose253_seed831.pt
      done
    done
    $PY -m kartbridge.eval.report --base contract_2seeds \
        --runs contract_2seeds=experiments/main_method/results/stk/contract_2seeds \
        depth_anything=runs/eval/depth_anything dinov2_depth_anything=runs/eval/dinov2_depth_anything
    ;;
  mkw)
    for row in $ROWS; do MKW_MODELS=$row bash tools/mkw/chain.sh zero_shot; done
    ;;
  *)
    sed -n '2,8p' "$0"; exit 2 ;;
esac
