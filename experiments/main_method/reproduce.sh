#!/bin/bash
# Reproduce experiments/main_method: the benchmark's main method.
# usage: bash experiments/main_method/reproduce.sh tables|train|evaluate|offline|mkw
#   tables    recompute the tables of the README from the saved results; a minute, no simulator
#   train     the four road models of configs/road_contract.yaml on the dataset release v1
#   evaluate  the 30 unseen tracks (main score and 2 s rule) and the final test tracks, with the tracked road
#             models of checkpoints/, or your own with MODELS="runs/road_models/contract/seed831.pt ..."
#   offline   the offline regret on the dataset's frames (needs the dataset release v1)
#   mkw       Mario Kart Wii, zero-shot: the comparison protocol and the races (MKW_ROOT, docs/mario_kart_wii.md)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run python}
HERE=experiments/main_method/results/stk
MODELS=${MODELS:-$(for seed in 831 832 833 834; do echo checkpoints/road_contract_seed$seed.pt; done)}
MODELS=$(echo $MODELS)
PIPE="--teacher checkpoints/btr_geometry_teacher_seed831_600k.pt --road-model $MODELS --mirror"
PIPE="$PIPE --odometry checkpoints/odometry_pose253_seed831.pt"

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    $PY -m kartbridge.eval.report --base contract --runs contract=$HERE/contract \
        baseline=experiments/road_reader_variants/results/stk/baseline \
        teacher_true_road=experiments/baselines/results/stk/teacher_true_road
    $PY -m kartbridge.eval.report --split test --runs contract_test=$HERE/contract_test
    ;;
  train)
    for seed in 831 832 833 834; do
      $PY -m kartbridge.models.road_model --recipe configs/road_contract.yaml --seed $seed \
          --output runs/road_models/contract/seed$seed.pt
    done
    ;;
  evaluate)
    $PY -m kartbridge.eval.unseen pipeline --output runs/eval/contract -- $PIPE
    $PY -m kartbridge.eval.unseen pipeline --offroad-seconds beside --output runs/eval/contract_2s -- $PIPE
    $PY -m kartbridge.eval.unseen pipeline --split test --output runs/eval/contract_test -- $PIPE
    # The new evaluation against the saved one: a second run differs by a few starts.
    $PY -m kartbridge.eval.report --base saved --runs saved=$HERE/contract new=runs/eval/contract
    ;;
  offline)
    $PY -m kartbridge.eval.offline_regret --road-models $MODELS --ensemble \
        --output runs/studies/offline_regret/contract.json
    $PY -m kartbridge.eval.offline_regret --data runs/data/contract/own --road-models $MODELS --ensemble \
        --output runs/studies/offline_regret/contract_own.json
    ;;
  mkw)
    MKW_MODELS=contract bash tools/mkw/chain.sh zero_shot race_rescue
    ;;
  *)
    sed -n '2,9p' "$0"; exit 2 ;;
esac
