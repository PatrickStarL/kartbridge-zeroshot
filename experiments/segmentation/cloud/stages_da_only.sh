#!/bin/bash
# After cloud/stages_da.sh: Depth Anything depth alone as the road reader. The depth + masks reader (428) beat masks
# (368); this says how much of that is the masks and how much the depth, and whether a Mario Kart Wii driver would
# need the segmenter at all. Same protocol and bookkeeping (~/stages.log, runs/kb/done.txt, resumable). Two lanes:
#   lane 1 (GPU): da road models, seeds 831 and 832, 16 epochs as pseg_mix (no colour mix, 1 channel per frame).
#   lane 2 (closed loop): the two-seed ensemble first, then seed 831 alone.
#     tmux new-session -d -s stages "bash ~/kb/cloud/stages_da_only.sh >> ~/stages_raw.log 2>&1"
source ~/kb/cloud/stages_stk15.sh --lib

lane1() {
  for seed in 831 832; do
    step road_da_$seed 86400 $P road-train --kind da --seed $seed --epochs 16
    [ -f $K/road/da_seed$seed.json ] && say "road_da_$seed: $(uv run python -c "
import json, numpy as np; r = json.load(open('$K/road/da_seed$seed.json'))['unseen']
m = lambda k: np.nanmean([v['all_frames'][k] for v in r.values()])
print(f\"unseen aim error {m('aim_lateral_mae_m'):.2f} m, same action {m('same_action'):.3f}, within one level {m('action_within_one_level'):.3f}\")")"
  done
  touch $K/lane1.over
  say "lane 1 (depth only training) over"
}

lane2() {
  closed_loop da_831_832 $K/road/da_seed831.pt $K/road/da_seed832.pt
  closed_loop da_831 $K/road/da_seed831.pt
  say "lane 2 (depth only closed loop) over"
}

say "=== depth-only stages start"
rm -f $K/lane1.over
lane1 &
lane2 &
wait
say "=== depth-only stages over"
