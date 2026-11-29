#!/bin/bash
# Keeps BTR_STK_v11_cap15_s0 training until 10M steps (approved by the user 2026-11-25):
# - clean stop + resume when the trainer's memory passes 6.6 GB (it grows slowly; it was OOM-killed at 7.5 GB)
# - resume after any crash
# Log: btr_dash/keep_alive.log
P=/path/to/rl_learning/project; RUN=$P/runs/BTR_STK_v11_cap15_s0; LOG=$P/runs/btr_logs/BTR_STK_v11_cap15_s0.log
log(){ echo "[$(date '+%F %T')] $*"; }
start(){
  cd $P && SUPERTUXKART_ASSETS_DIR=$P/pv3_tracks GALLIUM_DRIVER=d3d12 MALLOC_ARENA_MAX=2 nohup /path/to/conda/envs/kart/bin/python -u \
    kartbridge/train_stk.py --resume $RUN >> $LOG 2>&1 &
  log "started trainer pid $!"
}
# exact trainer process: the python binary running train_stk.py on this run (never matches a shell)
tpid(){ pgrep -f "^/path/to/conda/envs/kart/bin/python -u kartbridge/train_stk[.]py --resume $RUN" | head -1; }
while true; do
  [ -f $RUN/model_40M.model ] && { log "10M reached, exiting"; exit 0; }
  T=$(tpid)
  if [ -z "$T" ]; then
    sleep 20; T=$(tpid)
    [ -z "$T" ] && { log "no trainer running: resuming"; start; sleep 120; continue; }
  fi
  R=$(awk '/VmRSS/{print $2}' /proc/$T/status 2>/dev/null)
  if [ -n "$R" ] && [ "$R" -gt 6600000 ]; then
    log "trainer $T RSS ${R} kB > 6.6 GB: clean stop + resume"
    kill -TERM $T
    for i in $(seq 1 120); do kill -0 $T 2>/dev/null || break; sleep 5; done
    start; sleep 120
  fi
  sleep 60
done
