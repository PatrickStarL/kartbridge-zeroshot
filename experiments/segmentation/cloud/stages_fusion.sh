#!/bin/bash
# After cloud/stages_stk15.sh: do masks help next to DINOv2? Same protocol and bookkeeping (~/stages.log,
# runs/kb/done.txt, resumable). Two lanes at once:
#   lane 1 (training): fusion road models (DINOv2 on RGB + predicted masks, stk15_pipeline.py FusionNet), seeds 831
#     and 832, 8 epochs as dino.
#   lane 2 (closed loop): (A) the dino and pseg_mix two-seed models averaged, no training; then (B) fusion 831 and
#     the fusion 831 + 832 ensemble as soon as their weights exist.
#     tmux new-session -d -s stages "bash ~/kb/cloud/stages_fusion.sh >> ~/stages_raw.log 2>&1"
source ~/kb/cloud/stages_stk15.sh --lib

lane1() {
  for seed in 831 832; do
    step road_fusion_$seed 86400 $P road-train --kind fusion --seed $seed --epochs 8
    [ -f $K/road/fusion_seed$seed.json ] && say "road_fusion_$seed: $(uv run python -c "
import json, numpy as np; r = json.load(open('$K/road/fusion_seed$seed.json'))['unseen']
m = lambda k: np.nanmean([v['all_frames'][k] for v in r.values()])
print(f\"unseen aim error {m('aim_lateral_mae_m'):.2f} m, same action {m('same_action'):.3f}, within one level {m('action_within_one_level'):.3f}\")")"
  done
  touch $K/lane1.over
  say "lane 1 (fusion training) over"
}

lane2() {
  closed_loop dino_pseg_mix_831_832 $K/road/dino_seed831.pt $K/road/dino_seed832.pt \
    $K/road/pseg_mix_seed831.pt $K/road/pseg_mix_seed832.pt
  closed_loop fusion_831 $K/road/fusion_seed831.pt
  closed_loop fusion_831_832 $K/road/fusion_seed831.pt $K/road/fusion_seed832.pt
  say "lane 2 (fusion closed loop) over"
}

say "=== fusion stages start"
rm -f $K/lane1.over
lane1 &
lane2 &
wait
say "=== fusion stages over"
