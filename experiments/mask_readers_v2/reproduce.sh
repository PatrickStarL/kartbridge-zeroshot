#!/bin/bash
# Reproduce experiments/mask_readers_v2: road readers with segmentation masks, on the dataset release v2.
# usage: bash experiments/mask_readers_v2/reproduce.sh tables|train|evaluate
#   tables    recompute the tables of the README from results/per_track.csv; a minute, no simulator
#   train     the segmenters (runs/seg), two seeds of each road model recipe, and the original BTR (seed 831)
#   evaluate  the 30 unseen tracks with both off-road rules for each reader, and the offline regret
# Unpack release v2 first: tools/setup/unpack_dataset.py --release v2 (docs/setup.md section 4).
# Every step but tables needs transformers, an optional extra of uv.lock; PY installs it.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-uv run --extra transformers python}
READERS="mask:road_mask scratch:road_scratch seg_only:road_seg_only dinov2:road_contract"
two() { echo runs/road_models/v2_$1/seed831.pt runs/road_models/v2_$1/seed832.pt; }
PIPE="--teacher checkpoints/btr_geometry_teacher_seed831_600k.pt --mirror --odometry checkpoints/odometry_pose253_seed831.pt"

case ${1:-} in
  tables)
    $PY tools/run/tables.py --check
    ;;
  train)
    $PY -m kartbridge.models.segmenter_train --output runs/seg
    for reader in $READERS; do
      for seed in 831 832; do
        $PY -m kartbridge.models.road_model --recipe configs/${reader#*:}.yaml --seed $seed \
            --output runs/road_models/v2_${reader%%:*}/seed$seed.pt
      done
    done
    bash tools/run/night_run.sh btr_rgb_contract_original 831 runs/rl/v2_original_seed831
    ;;
  evaluate)
    for rule in main beside; do
      for reader in $READERS; do
        name=${reader%%:*}
        $PY -m kartbridge.eval.unseen pipeline --offroad-seconds $rule --output runs/eval/v2_${name}_$rule -- \
            $PIPE --road-model $(two $name)
      done
      $PY -m kartbridge.eval.unseen policy --offroad-seconds $rule --output runs/eval/v2_original_$rule -- \
          --checkpoint runs/rl/v2_original_seed831/policy.pt
      $PY -m kartbridge.eval.report --base scratch --runs scratch=runs/eval/v2_scratch_$rule \
          mask=runs/eval/v2_mask_$rule seg_only=runs/eval/v2_seg_only_$rule dinov2=runs/eval/v2_dinov2_$rule \
          original=runs/eval/v2_original_$rule
    done
    for reader in $READERS; do
      name=${reader%%:*}
      $PY -m kartbridge.eval.offline_regret --road-models $(two $name) --ensemble \
          --output runs/studies/offline_regret/v2_$name.json
      $PY -m kartbridge.eval.offline_regret --data runs/data/contract/own --road-models $(two $name) --ensemble \
          --output runs/studies/offline_regret/v2_${name}_own.json
    done
    ;;
  *)
    sed -n '2,8p' "$0"; exit 2 ;;
esac
