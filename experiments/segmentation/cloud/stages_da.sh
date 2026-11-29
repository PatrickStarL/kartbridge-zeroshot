#!/bin/bash
# After cloud/stages_fusion.sh: Depth Anything in STK 1.5. The old game's best reader was Depth Anything depth with
# the segmenter's masks (scripts/seg_compare.py, 113/120); here it was never tried. Same protocol and bookkeeping
# (~/stages.log, runs/kb/done.txt, resumable). Two lanes at once:
#   lane 1 (GPU): Depth Anything V2-Small depth of every stored frame (stk15_pipeline.py da), then road models:
#     dapseg_mix (depth + masks, from scratch, 16 epochs as pseg_mix) and fusion_da (DINOv2 on RGB with the depth
#     beside it, 8 epochs as dino and fusion), seeds 831 and 832.
#   lane 2 (closed loop): the two-seed ensembles as soon as their weights exist, then seed 831 alone.
#     tmux new-session -d -s stages "bash ~/kb/cloud/stages_da.sh >> ~/stages_raw.log 2>&1"
source ~/kb/cloud/stages_stk15.sh --lib

offline() {  # offline <kind> <seed>: the unseen-track means of a road model's report
  [ -f $K/road/$1_seed$2.json ] && say "road_$1_$2: $(uv run python -c "
import json, numpy as np; r = json.load(open('$K/road/$1_seed$2.json'))['unseen']
m = lambda k: np.nanmean([v['all_frames'][k] for v in r.values()])
print(f\"unseen aim error {m('aim_lateral_mae_m'):.2f} m, same action {m('same_action'):.3f}, within one level {m('action_within_one_level'):.3f}\")")"
}

lane1() {
  step da_depth 21600 $P da
  for job in "dapseg_mix 831" "dapseg_mix 832" "fusion_da 831" "fusion_da 832"; do
    set -- $job
    epochs=16; [ $1 = fusion_da ] && epochs=8
    step road_$1_$2 86400 $P road-train --kind $1 --seed $2 --epochs $epochs
    offline $1 $2
  done
  touch $K/lane1.over
  say "lane 1 (depth training) over"
}

lane2() {
  closed_loop dapseg_mix_831_832 $K/road/dapseg_mix_seed831.pt $K/road/dapseg_mix_seed832.pt
  closed_loop fusion_da_831_832 $K/road/fusion_da_seed831.pt $K/road/fusion_da_seed832.pt
  closed_loop dapseg_mix_831 $K/road/dapseg_mix_seed831.pt
  closed_loop fusion_da_831 $K/road/fusion_da_seed831.pt
  say "lane 2 (depth closed loop) over"
}

say "=== depth stages start"
rm -f $K/lane1.over
lane1 &
lane2 &
wait
say "=== depth stages over"
