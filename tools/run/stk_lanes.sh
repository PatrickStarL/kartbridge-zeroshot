#!/bin/bash
# usage: bash tools/run/stk_lanes.sh <name> <none|2.0> <road models...>
# The pipeline (contract teacher, odometry, mirror) on the 30 unseen tracks x 20 starts, LANES processes side by side
# (default 4), one report per track in runs/eval/<name>, as kartbridge.eval.unseen writes them; a track whose report
# exists is skipped, so a stopped run is started again with the same command. none = the main off-road rule,
# 2.0 = the one reported beside it. Then: uv run python -m kartbridge.eval.report --base contract_main --runs ...
export PATH=$HOME/.local/bin:$PATH MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
cd "$(dirname "$0")/../.."
NAME=$1; OFF=$2; shift 2; MODELS="$*"
OUT=runs/eval/$NAME; mkdir -p $OUT
TRACKS=$(uv run python -c "from kartbridge.contract import tracks; print(' '.join(tracks('unseen')))")
LANES=${LANES:-4}
lane() {
  local i=0
  for t in $TRACKS; do
    i=$((i+1)); [ $((i % LANES)) = $1 ] || continue
    [ -f $OUT/$t.json ] && continue
    uv run python -m kartbridge.eval.pipeline --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt \
      --road-model $MODELS --mirror --odometry checkpoints/odometry_pose253_seed831.pt \
      --track $t --panel validation --offroad-seconds $OFF --asset-root runs/data/addons/stk-1.5 \
      --output $OUT/$t.json > $OUT/$t.log 2>&1 || echo $t >> $OUT/failed.txt
  done
}
for l in $(seq 0 $((LANES-1))); do lane $l & done; wait
echo "$(date '+%m-%d %T') $NAME: $(ls $OUT/*.json 2>/dev/null | wc -l)/30"
