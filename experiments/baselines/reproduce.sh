#!/bin/bash
# Reproduce experiments/baselines: the teacher on the true road, pixel BTR and the student.
# usage: bash experiments/baselines/reproduce.sh tables|evaluate|train <run>
#   tables       recompute the table of the README from the saved results; a minute, no simulator
#   evaluate     the 30 unseen tracks with each tracked checkpoint
#   train <run>  teacher, pixel_rl_clean253, pixel_contract, pixel_contract_original or student (seed 831; SEED=832 ...)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}
HERE=experiments/baselines/results/stk
SEED=${SEED:-831}

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    $PY -m kartbridge.eval.report --base baseline --runs baseline=experiments/road_reader_variants/results/stk/baseline \
        teacher_true_road=$HERE/teacher_true_road pixel_rl_clean253=$HERE/pixel_rl_clean253 student_first=$HERE/student_first
    ;;
  evaluate)
    for run in teacher_true_road:btr_geometry_teacher_seed831_600k pixel_rl_clean253:btr_rgb_clean253_seed831_3000k \
               student_first:student_seed831_856k; do
      name=${run%%:*}
      $PY -m kartbridge.eval.unseen policy --output runs/eval/$name -- --checkpoint checkpoints/${run#*:}.pt
      $PY -m kartbridge.eval.report --base saved --runs saved=$HERE/$name new=runs/eval/$name
    done
    ;;
  train)
    case ${2:-} in
      teacher) EXTRA="--steps 600000" bash tools/run/night_run.sh btr_geometry_teacher $SEED runs/teacher/seed$SEED ;;
      pixel_rl_clean253) bash tools/run/night_run.sh btr_rgb_clean253 $SEED runs/rl/clean253_seed$SEED ;;
      pixel_contract) bash tools/run/night_run.sh btr_rgb_contract $SEED runs/rl/contract_seed$SEED ;;
      pixel_contract_original) bash tools/run/night_run.sh btr_rgb_contract_original $SEED runs/rl/contract_original_seed$SEED ;;
      student) MODULE=kartbridge.rl.distill CHECKPOINT=student.pt \
          EXTRA="--teacher checkpoints/btr_geometry_teacher_seed831_600k.pt" \
          bash tools/run/night_run.sh distill_student $SEED runs/student/contract_seed$SEED ;;
      *) echo "name a run: teacher, pixel_rl_clean253, pixel_contract, pixel_contract_original or student"; exit 2 ;;
    esac
    ;;
  *)
    sed -n '2,6p' "$0"; exit 2 ;;
esac
