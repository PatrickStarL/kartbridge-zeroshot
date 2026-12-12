#!/bin/bash
# Step A (already running in tmux 'depth') -> its generalization row (background) + Step B -> B's row.
K=${K:-$(cd "$(dirname "$0")" && pwd)}; R=${R:-$K/../runs}
until grep -q "queue done" $R/queue_depth.log; do sleep 60; done
$K/cross_eval.sh $R/BTR_STK_lighthouse_depth_gt_k1_s0 > $R/cross_depth_gt.log 2>&1 &
$K/run_queue.sh lighthouse:5000000:depth_da
$K/cross_eval.sh $R/BTR_STK_lighthouse_depth_da_k1_s0 > $R/cross_depth_da.log 2>&1
wait
echo "[$(date '+%F %T')] chain done"
