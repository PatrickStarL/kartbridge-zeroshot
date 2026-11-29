#!/bin/bash
# Multi-track run -> pick its best checkpoint from evals.log (finish rate, then mean laps, then lower % of AI time)
# and race it 10 times on every track: the training tracks and the held-out ones. Two tracks at a time.
#   ./final_eval.sh <run_dir> <tag> <tracks...>
RUN=$1; TAG=$2; shift 2; TRACKS="$@"
K=/path/to/stk_btr/src
PY=/path/to/conda/envs/kart/bin/python
OUT=/path/to/stk_btr/runs/cross_track; mkdir -p $OUT
best=$($PY - "$RUN/evals.log" <<'P'
import re, sys
best = None
for line in open(sys.argv[1]):
    m = re.match(r"(model_\d+M) .*?finish rate ([\d.]+) \| mean laps ([\d.]+).*?\(finished\) ([\d.na]+)s", line)
    if not m: continue
    t = float(m.group(4)) if m.group(4) != "nan" else 1e9
    key = (float(m.group(2)), float(m.group(3)), -t)
    if best is None or key > best[0]: best = (key, m.group(1))
print(best[1])
P
)
echo "[$(date '+%F %T')] $RUN best=$best"
CVD=""; grep -q '"obs": "depth_da' "$RUN/args.json" && CVD=0
run1() { t=$1; f=$OUT/${TAG}_${best}_on_${t}.log
  LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=$CVD timeout 7200 $PY -u $K/eval_stk.py --model $RUN/$best.model --track $t --episodes 10 --device cpu > $f 2>&1
  echo "[$(date '+%F %T')] $TAG ($best) on $t: $(grep 'episodes |' $f | cut -d'|' -f2-4)"; }
set -- $TRACKS
while [ $# -gt 0 ]; do
  run1 $1 & [ $# -gt 1 ] && run1 $2 &
  wait; shift; [ $# -gt 0 ] && shift
done
echo "[$(date '+%F %T')] final eval done"
