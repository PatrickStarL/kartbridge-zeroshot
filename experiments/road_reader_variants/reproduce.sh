#!/bin/bash
# Reproduce experiments/road_reader_variants: four pipelines that differ in their road models only.
# usage: bash experiments/road_reader_variants/reproduce.sh tables|evaluate|train <recipe>
#   tables           recompute the table of the README from the saved results; a minute, no simulator
#   evaluate         the 30 unseen tracks with each tracked set of four road models
#   train <recipe>   four seeds of configs/<recipe>.yaml, e.g. road_baseline; DATA_ROOT=runs/data/contract_280x150
#                    for road_final_280x150, whose frames are collected at 280x150 (docs/setup.md section 4)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}
HERE=experiments/road_reader_variants/results/stk
TEACHER=checkpoints/btr_geometry_teacher_seed831_600k.pt
ODOMETRY=checkpoints/odometry_pose253_seed831.pt
four() { echo checkpoints/$1_seed831.pt checkpoints/$1_seed832.pt checkpoints/$1_seed833.pt checkpoints/$1_seed834.pt; }

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    $PY -m kartbridge.eval.report --base baseline --runs baseline=$HERE/baseline \
        dinov2_three_kinds=$HERE/dinov2_three_kinds varied_4_29=$HERE/varied_4_29 final_280x150=$HERE/final_280x150
    ;;
  evaluate)
    for run in baseline:road_rgb253_combined dinov2_three_kinds:road_rgb253_combined_dinov2 \
               varied_4_29:road_varied253_dinov2 final_280x150:road_final_280x150; do
      name=${run%%:*}
      $PY -m kartbridge.eval.unseen pipeline --output runs/eval/$name -- \
          --teacher $TEACHER --road-model $(four ${run#*:}) --mirror --odometry $ODOMETRY
      $PY -m kartbridge.eval.report --base saved --runs saved=$HERE/$name new=runs/eval/$name
    done
    ;;
  train)
    recipe=${2:?name a recipe, e.g. road_baseline}
    for seed in 831 832 833 834; do
      $PY -m kartbridge.models.road_model --recipe configs/$recipe.yaml --seed $seed ${DATA_ROOT:+--root $DATA_ROOT} \
          --output runs/road_models/$recipe/seed$seed.pt
    done
    ;;
  *)
    sed -n '2,8p' "$0"; exit 2 ;;
esac
