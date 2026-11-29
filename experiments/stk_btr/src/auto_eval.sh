#!/bin/bash
# Greedy-eval every new checkpoint of a run (CPU policy + software GL so training is not slowed).
# One summary line per checkpoint is printed and appended to <run>/evals.log.
# Multi-track runs (track = comma list): 3 races on each training track, one track after another; the per-track
# lines go to <run>/evals_tracks.log and evals.log gets the pooled line (race time there is normalised: % of AI time).
RUN=${1:-/path/to/stk_btr/runs/BTR_STK_lighthouse_gray_k1_s0}
K=/path/to/stk_btr/src
PY=/path/to/conda/envs/kart/bin/python
cd $K
touch "$RUN/evals.log"
# depth_da runs need the GPU for Depth Anything (the policy itself still runs on CPU); others stay CPU-only
CVD=""; grep -q '"obs": "depth_da' "$RUN/args.json" 2>/dev/null && CVD=0
TRACKS=$($PY -c "import json;print(json.load(open('$RUN/args.json'))['track'])")
while true; do
  for m in $(ls "$RUN"/model_*M.model 2>/dev/null | sort -V); do
    n=$(basename "$m" .model)
    grep -q "^$n " "$RUN/evals.log" && continue
    sleep 5
    if [[ "$TRACKS" != *,* ]]; then
      out=$(LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=$CVD timeout 1500 $PY -u $K/eval_stk.py --model "$m" --episodes 10 --device cpu 2>&1)
      best=$(echo "$out" | grep "^ep" | awk '{print $6}' | sort -g | tail -1)
      line="$n ($(( ${n//[!0-9]/} * 250 ))k steps) | $(echo "$out" | grep "episodes |") | best laps $best"
    else
      tmp=$(mktemp -d)
      for t in ${TRACKS//,/ }; do
        LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=$CVD timeout 1500 $PY -u $K/eval_stk.py --model "$m" --track $t --episodes 3 --device cpu > $tmp/$t.log 2>&1
        echo "$n $t | $(grep 'episodes |' $tmp/$t.log)" >> "$RUN/evals_tracks.log"
      done
      line=$($PY $K/pool_evals.py "$n" $tmp)
      rm -rf $tmp
    fi
    echo "$line" >> "$RUN/evals.log"
    echo "$line"
  done
  sleep 60
done
