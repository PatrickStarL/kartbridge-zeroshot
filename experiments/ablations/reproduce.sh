#!/bin/bash
# Reproduce experiments/ablations: one layer of the main method changed, two seeds against its seeds 831 and 832.
# usage: bash experiments/ablations/reproduce.sh tables|train <ablation>|evaluate <ablation>
#   tables               recompute the table of the README from the saved results; a minute, no simulator
#   train <ablation>     seeds 831 and 832 of configs/road_ablation_<ablation>.yaml (kinds, augment or encoder)
#   evaluate <ablation>  the 30 unseen tracks with the two seeds, then the report against contract_2seeds; kinds
#                        uses the tracked road models of checkpoints/ unless it was trained again here
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}
BASE=experiments/main_method/results/stk/contract_2seeds

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    $PY -m kartbridge.eval.report --base contract_2seeds --runs contract_2seeds=$BASE \
        ablation_kinds=experiments/ablations/results/stk/ablation_kinds
    ;;
  train)
    name=${2:?name an ablation: kinds, augment or encoder}
    for seed in 831 832; do
      $PY -m kartbridge.models.road_model --recipe configs/road_ablation_$name.yaml --seed $seed \
          --output runs/road_models/ablation_$name/seed$seed.pt
    done
    ;;
  evaluate)
    name=${2:?name an ablation: kinds, augment or encoder}
    models="runs/road_models/ablation_$name/seed831.pt runs/road_models/ablation_$name/seed832.pt"
    if [ ! -f runs/road_models/ablation_$name/seed831.pt ] && [ -f checkpoints/road_ablation_${name}_seed831.pt ]; then
      models="checkpoints/road_ablation_${name}_seed831.pt checkpoints/road_ablation_${name}_seed832.pt"
    fi
    $PY -m kartbridge.eval.unseen pipeline --output runs/eval/ablation_$name -- \
        --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt --road-model $models \
        --mirror --odometry checkpoints/odometry_pose253_seed831.pt
    $PY -m kartbridge.eval.report --base contract_2seeds --runs contract_2seeds=$BASE ablation_$name=runs/eval/ablation_$name
    ;;
  *)
    sed -n '2,7p' "$0"; exit 2 ;;
esac
