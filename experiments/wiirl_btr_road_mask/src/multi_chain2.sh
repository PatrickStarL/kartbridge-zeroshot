#!/bin/bash
# Round 2 (Oct 30): B2 (depth_da_dino) resumes to 6M, then B1 (depth_da) continues 6M -> 10M.
# Each run: train + per-checkpoint eval on the 4 training tracks, then the best checkpoint races all 6 tracks.
# Auto-restart: if training crashes (e.g. WSL "CUDA error: unknown error"), a broken resume_latest is removed
# and the run resumes from its newest good checkpoint, up to 3 times.
# Launch:  tmux new-session -d -s multi2 "bash experiments/wiirl_btr_road_mask/src/multi_chain2.sh >> experiments/wiirl_btr_road_mask/runs/multi_chain2.log 2>&1"
# To stop: kill this script first, then  kill -TERM <train_stk pid>  (saves resume_latest), then the auto_eval loop.
K=${K:-$(cd "$(dirname "$0")" && pwd)}
R=${R:-$K/../runs}
PY=${PY:-python}
ALL="lighthouse zengarden hacienda scotland snowmountain olivermath"
log() { echo "[$(date '+%F %T')] $*"; }

clean_resume() {   # drop a resume_latest that is missing its json or is too small to be real weights
  d=$1; m=$d/resume_latest.model
  if [ -f $m ] && { [ ! -f $d/resume_latest.json ] || [ $(stat -c %s $m) -lt 1000000 ]; }; then
    log "removing broken $m"; rm -f $m $d/resume_latest.json
  fi
}

train() {   # train <obs> <steps>
  obs=$1; steps=$2; dir=$R/BTR_STK_multi4_${obs}_k1_s0; final=$dir/model_$((steps / 250000))M.model
  [ -f $final ] && { log "$obs already at $steps"; return; }
  $K/auto_eval.sh $dir >> $R/auto_eval_multi4_${obs}.log 2>&1 &
  ep=$!
  for try in 1 2 3 4; do
    clean_resume $dir
    log "resume $obs to $steps (try $try)"
    GALLIUM_DRIVER=d3d12 $PY -u $K/train_stk.py --resume $dir --steps $steps >> $R/train_multi4_${obs}.log 2>&1
    rc=$?
    [ -f $final ] && { log "$obs reached $steps (exit $rc)"; break; }
    log "$obs crashed (exit $rc); last lines:"; tail -3 $R/train_multi4_${obs}.log
    sleep 120
  done
  [ -f $final ] || log "$obs gave up after 4 tries"
  for i in $(seq 120); do   # let the eval loop catch up (at most 2 h), then stop it
    [ "$(ls $dir/model_*M.model | wc -l)" -le "$(grep -c . $dir/evals.log)" ] && break; sleep 60; done
  kill $ep; pkill -f "eval_stk.py --model $dir" 2>/dev/null
  $PY $K/plot_run.py $dir
}

train depth_da_dino 6000000
$K/final_eval.sh $R/BTR_STK_multi4_depth_da_dino_k1_s0 multi4_depth_da_dino $ALL > $R/final_multi4_depth_da_dino.log 2>&1
log "B2 final eval done"
train depth_da 10000000
$K/final_eval.sh $R/BTR_STK_multi4_depth_da_k1_s0 multi4_depth_da_10M $ALL > $R/final_multi4_depth_da_10M.log 2>&1
log "chain done"
