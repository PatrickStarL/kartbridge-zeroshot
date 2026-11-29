#!/bin/bash
# After the STK 1.5 collection: segmenter, road models, closed loop with qilin's teacher. Two lanes at once:
#   lane 1 (training, GPU): segmenter (2 cross-fit folds + full), then road models in the order of the comparison.
#   lane 2 (closed loop): qilin's own 4.29 DINOv2 models first (the anchor: his 428/600), then each of our road models
#     as soon as its weights exist, then the two-seed ensembles. 30 unseen tracks x 20 starts each, his 600k teacher,
#     his odometry for the speed, mirror-averaged reading, no off-road limit (his main score). 3 tracks at a time.
# Status: ~/stages.log. Resumable: a finished step (runs/kb/done.txt) or track (its json) is skipped on restart:
#     tmux new-session -d -s stages "bash ~/kb/cloud/stages_stk15.sh >> ~/stages_raw.log 2>&1"
set -u
export PATH=$HOME/.local/bin:$PATH UV_NO_SYNC=1
cd ~/kb/qilin
P="uv run python -u $HOME/kb/scripts/stk15_pipeline.py"
ST=~/stages.log
K=runs/kb
DONE=$K/done.txt
TEACHER=checkpoints/btr_geometry_teacher_seed831_600k.pt
ODOM=checkpoints/odometry_pose253_seed831.pt
SEG=$K/seg/segformer_full.pt
mkdir -p $K/logs $K/eval
touch $DONE
say() { echo "$(date +%H:%M) $*" >> $ST; }

step() {  # step <name> <timeout s> <command...>: skip if done, else up to 3 tries
  local name=$1 limit=$2; shift 2
  grep -qx "$name" $DONE && return 0
  for try in 1 2 3; do
    say "$name: start (try $try)"
    if timeout $limit "$@" >> $K/logs/$name.log 2>&1; then
      echo "$name" >> $DONE; say "$name: ok"; return 0
    fi
    say "$name: FAILED (exit $?), log $K/logs/$name.log"; sleep 30
  done
  say "$name: gave up"; return 1
}

unseen=$(uv run python -c "import json; print(' '.join(['lighthouse','hacienda','zengarden','snowtuxpeak','scotland','abyss'] + json.load(open('configs/heldout_addons.json'))['heldout_addons']))")

summary() {  # summary <eval folder>
  uv run python - "$1" <<'EOF'
import json, sys
from pathlib import Path
rows = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
done = sum(r["summary"]["policy"]["completed"] for r in rows)
starts = sum(r["summary"]["policy"]["episodes"] for r in rows)
passed = sum(r["summary"]["policy"]["completed"] >= 18 for r in rows)
print(f"{Path(sys.argv[1]).name}: {done}/{starts} starts completed on {len(rows)} tracks, {passed} tracks at 18/20 or more")
EOF
}

closed_loop() {  # closed_loop <name> <road model paths...>: ours (masks go through the segmenter when needed)
  local name=$1; shift
  local out=$K/eval/$name models="$*"
  grep -qx "eval_$name" $DONE && return 0
  for m in $models; do until [ -f $m ] || [ -f $K/lane1.over ]; do sleep 120; done; [ -f $m ] || { say "eval_$name: no $m, skipped"; return 1; }; done
  until [ -f $SEG ] || [ -f $K/lane1.over ]; do sleep 120; done
  mkdir -p $out
  say "eval_$name: start"
  printf '%s\n' $unseen | xargs -P 3 -I{} bash -c "
    [ -f $out/{}.json ] && exit 0
    for try in 1 2; do
      timeout 10800 $P probe --road-model $models --segmenter $SEG --odometry $ODOM --mirror --track {} \
        --output $out/{}.json >> $out/{}.log 2>&1 && exit 0
    done
    echo {} >> $out/failed.txt"
  echo "eval_$name" >> $DONE
  say "eval_$name: $(summary $out)"
}

anchor() {  # qilin's own pipeline of 4.29 on this machine, with his tools/run/teacher_probe.py
  local out=$K/eval/qilin_4.29_dinov2
  grep -qx eval_anchor $DONE && return 0
  mkdir -p $out
  say "eval_anchor (qilin 4.29, his four DINOv2 road models): start"
  printf '%s\n' $unseen | xargs -P 3 -I{} bash -c "
    [ -f $out/{}.json ] && exit 0
    for try in 1 2; do
      timeout 10800 uv run python tools/run/teacher_probe.py --teacher $TEACHER \
        --road-model checkpoints/road_varied253_dinov2_seed83{1,2,3,4}.pt --mirror --odometry $ODOM \
        --asset-root runs/data/addons/stk-1.5 --track {} --output $out/{}.json >> $out/{}.log 2>&1 && exit 0
    done
    echo {} >> $out/failed.txt"
  echo eval_anchor >> $DONE
  say "eval_anchor: $(summary $out)"
}

lane1() {
  step seg_train 14400 $P seg-train --init $HOME/kb/weights/segformer_b0_real_addon_pv3.pt
  for job in "pseg_mix 831" "rgb 831" "seg 831" "dino 831" "pseg_mix 832" "rgb 832" "dino 832" "seg 832"; do
    set -- $job
    # DINOv2 at input scale 2 reads 4 frames of 280x150 per sample: 16 epochs over 100k frames would take most of a
    # day on a T4. 8 epochs is qilin's own recipe for his final DINOv2 road models (4.34).
    epochs=16; [ $1 = dino ] && epochs=8
    step road_$1_$2 86400 $P road-train --kind $1 --seed $2 --epochs $epochs
    [ -f $K/road/$1_seed$2.json ] && say "road_$1_$2: $(uv run python -c "
import json, numpy as np; r = json.load(open('$K/road/$1_seed$2.json'))['unseen']
m = lambda k: np.mean([v['all_frames'][k] for v in r.values()])
print(f\"unseen aim error {m('aim_lateral_mae_m'):.2f} m, same action {m('same_action'):.3f}, within one level {m('action_within_one_level'):.3f}\")")"
  done
  touch $K/lane1.over
  say "lane 1 (training) over"
}

lane2() {
  anchor
  closed_loop pseg_mix_831 $K/road/pseg_mix_seed831.pt
  closed_loop rgb_831 $K/road/rgb_seed831.pt
  closed_loop dino_831 $K/road/dino_seed831.pt
  closed_loop pseg_mix_831_832 $K/road/pseg_mix_seed831.pt $K/road/pseg_mix_seed832.pt
  closed_loop rgb_831_832 $K/road/rgb_seed831.pt $K/road/rgb_seed832.pt
  closed_loop dino_831_832 $K/road/dino_seed831.pt $K/road/dino_seed832.pt
  say "lane 2 (closed loop) over"
}

# `source stages_stk15.sh --lib` only defines the above (cloud/stages_fusion.sh).
[ "${1:-}" = --lib ] && return 0

say "=== stages start"
rm -f $K/lane1.over
lane1 &
lane2 &
wait
say "=== all stages over"
