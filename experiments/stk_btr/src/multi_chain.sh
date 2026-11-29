#!/bin/bash
# Multi-track plan: B1 (Depth Anything only) then B2 (Depth Anything + DINOv2), same 4 training tracks, seed, steps.
# Each run: train + per-checkpoint eval on the 4 training tracks; then the best checkpoint races all 6 tracks
# (4 training + 2 held out). B1's final eval runs while B2 trains.
# Safe to rerun after a stop: finished runs are skipped, stopped runs resume from their newest weights.
# To stop: kill this script first, then  kill -TERM <train_stk pid>  (saves resume_latest), then the auto_eval loop.
K=/path/to/stk_btr/src
R=/path/to/stk_btr/runs
PY=/path/to/conda/envs/kart/bin/python
TR=lighthouse,zengarden,hacienda,scotland
ALL="lighthouse zengarden hacienda scotland snowmountain olivermath"
STEPS=${STEPS:-6000000}
train() {
  obs=$1; name=BTR_STK_multi4_${obs}_k1_s0; dir=$R/$name
  if [ -f $dir/model_$((STEPS / 250000))M.model ]; then echo "[$(date '+%F %T')] $name already done"; return; fi
  if [ -d $dir ]; then   # stopped earlier: continue it (warm resume, see train_stk.py)
    echo "[$(date '+%F %T')] resume $name ($STEPS steps on $TR)"
    GALLIUM_DRIVER=d3d12 $PY -u $K/train_stk.py --resume $dir --steps $STEPS >> $R/train_multi4_${obs}.log 2>&1 &
  else
    echo "[$(date '+%F %T')] start $name ($STEPS steps on $TR)"
    GALLIUM_DRIVER=d3d12 $PY -u $K/train_stk.py --track $TR --steps $STEPS --obs $obs --name $name > $R/train_multi4_${obs}.log 2>&1 &
  fi
  tp=$!
  until [ -d $dir ]; do sleep 5; done
  $K/auto_eval.sh $dir > $R/auto_eval_multi4_${obs}.log 2>&1 &
  ep=$!
  wait $tp
  echo "[$(date '+%F %T')] training $name exited ($?)"
  # let the eval loop catch up (at most 2 h), then stop it
  for i in $(seq 120); do
    [ "$(ls $dir/model_*M.model | wc -l)" -le "$(grep -c . $dir/evals.log)" ] && break; sleep 60; done
  kill $ep; pkill -f "eval_stk.py --model $dir" 2>/dev/null
  $PY $K/plot_run.py $dir
}
train depth_da
$K/final_eval.sh $R/BTR_STK_multi4_depth_da_k1_s0 multi4_depth_da $ALL > $R/final_multi4_depth_da.log 2>&1 &
fe=$!
train depth_da_dino
wait $fe
$K/final_eval.sh $R/BTR_STK_multi4_depth_da_dino_k1_s0 multi4_depth_da_dino $ALL > $R/final_multi4_depth_da_dino.log 2>&1
echo "[$(date '+%F %T')] chain done"
