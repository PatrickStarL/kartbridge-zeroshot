#!/bin/bash
# approved 2026-11-26: (1) 10M checkpoint, usual greedy test; (2) repeat runs of 5M and 10M: 2 more races per track,
# 3% random actions with different seeds (a greedy policy on a deterministic game would repeat the same race).
D=${D:-$(cd "$(dirname "$0")" && pwd)}
log(){ echo "[$(date '+%F %T')] $*"; }
log "10M test start"; bash $D/test_ckpt.sh model_40M.model new_10M > $D/test_new_10M.log 2>&1; log "10M test done"
export KB_EVAL_EPS=0.03
for ck in "model_20M.model 5M" "model_40M.model 10M"; do
  set -- $ck
  for r in 2 3; do
    export SEED=$((1000 + r)) KB_EVAL_SEED=$((1000 + r))
    log "repeat $2 r$r start"; bash $D/test_ckpt.sh $1 rep_$2_r$r > $D/test_rep_$2_r$r.log 2>&1; log "repeat $2 r$r done"
  done
done
log "all done"
