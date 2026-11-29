#!/bin/bash
# Train BTR on several tracks one after another (same config as the lighthouse run), each with auto_eval.
#   ./run_queue.sh zengarden:5000000 hacienda:6000000 lighthouse:5000000:depth_gt   (track:steps[:obs], obs defaults to gray)
cd /path/to/stk_btr/src
RUNS=/path/to/stk_btr/runs
export GALLIUM_DRIVER=d3d12
for job in "$@"; do
  IFS=: read -r track steps obs <<< "$job"; obs=${obs:-gray}
  dir=$RUNS/BTR_STK_${track}_${obs}_k1_s0
  echo "[$(date '+%F %T')] start $track for $steps steps -> $dir"
  /path/to/conda/envs/kart/bin/python -u /path/to/stk_btr/src/train_stk.py --track "$track" --steps "$steps" --obs "$obs" > "$RUNS/train_${track}_${obs}.log" 2>&1 &
  tp=$!
  until [ -d "$dir" ]; do sleep 5; done
  /path/to/stk_btr/src/auto_eval.sh "$dir" > "$RUNS/auto_eval_${track}_${obs}.log" 2>&1 &
  ep=$!
  wait $tp
  echo "[$(date '+%F %T')] training $track exited ($?)"
  # let the eval loop catch up on the last checkpoints, then stop it
  while [ "$(ls "$dir"/model_*M.model | wc -l)" -gt "$(grep -c . "$dir/evals.log")" ]; do sleep 60; done
  kill $ep; pkill -f "eval_stk.py --model $dir" 2>/dev/null
  /path/to/conda/envs/kart/bin/python /path/to/stk_btr/src/plot_run.py "$dir"
done
echo "[$(date '+%F %T')] queue done"
