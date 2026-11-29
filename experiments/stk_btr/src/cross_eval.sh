#!/bin/bash
# Generalization row for one run: pick its best checkpoint (10/10 finished, fastest; else most laps) from evals.log
# and race it 10 times on each other track.   ./cross_eval.sh <run_dir> [tracks...]
RUN=$1; shift; TRACKS=${@:-lighthouse zengarden hacienda}
K=/path/to/stk_btr/src
OUT=/path/to/stk_btr/runs/cross_track; mkdir -p $OUT
best=$(awk -F'|' '{split($1,a," "); fr=$3; sub(/.*finish rate /,"",fr); ml=$4; sub(/.*mean laps /,"",ml); sub(/ .*/,"",ml);
       t=$5; sub(/.*\(finished\) /,"",t); sub(/s.*/,"",t); if (t=="nan") t=1e9;
       key=(fr+0>=1 ? 0 : 1) * 1e12 + (fr+0>=1 ? t : -ml*1e6); if (best=="" || key<bk) {best=a[1]; bk=key}} END {print best}' $RUN/evals.log)
obs=$(python3 -c "import json;print(json.load(open('$RUN/args.json'))['obs'])"); own=$(python3 -c "import json;print(json.load(open('$RUN/args.json'))['track'])")
CVD=""; [ "$obs" = depth_da ] && CVD=0
echo "[$(date '+%F %T')] $RUN best=$best obs=$obs"
for t in $TRACKS; do
  [ "$t" = "$own" ] && continue
  ( LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=$CVD timeout 5400 /path/to/conda/envs/kart/bin/python -u $K/eval_stk.py \
      --model $RUN/$best.model --track $t --episodes 10 --device cpu > $OUT/${own}_${obs}_${best}_on_${t}.log 2>&1
    echo "[$(date '+%F %T')] ${own}_${obs} ($best) on $t: $(grep 'episodes |' $OUT/${own}_${obs}_${best}_on_${t}.log | cut -d'|' -f2-4)" ) &
done
wait
