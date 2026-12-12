#!/bin/bash
# The track-erasure arms on the offline testbed, on the contract's rule logs: seven arms, seeds 831 to 833, in two
# lanes, then the probes. Each step skips what is done; a run cut off is started again from nothing.
#   stage 1: track_detach, track_confuse, track_same, mask_background (the mask file first)
#   stage 2: the erasers fitted on each seed's detach encoder, then erase_none, erase_leace, erase_random
#   stage 3: the Q probe on the 30 unseen tracks and on every 8th training track, and the linear track identity
# usage: bash tools/run/erasure_screen.sh [stage ...]     (default: 1 2 3)
cd "$(dirname "$0")/../.."
P=${PY:-.venv/bin/python}; log=runs/offline/erasure_screen.log
mkdir -p runs/offline runs/studies/q_probe runs/studies/track_identity
note() { echo "$(date -u '+%m-%d %T') $*" >> $log; }

offline() {   # arm seed
  out=runs/offline/contract_$1_seed$2
  [ -f $out/policy.pt ] && return
  rm -rf $out
  if $P -m kartbridge.rl.offline --config configs/offline_local_contract_$1.yaml --seed $2 --output $out \
      > runs/offline/contract_$1_seed$2.log 2>&1; then note "offline $1 $2 done"; else note "offline $1 $2 FAILED"; fi
}

lane() {      # arm ... ; runs the arms one after another for each seed
  for seed in 831 832 833; do for arm in "$@"; do offline $arm $seed; done; done
}

stage1() {
  [ -f runs/masks/background_contract.pt ] || $P -m kartbridge.eval.track_identity mask \
      --keep-from checkpoints/background_keep_140x75.pt --output runs/masks/background_contract.pt \
      >> $log 2>&1
  lane track_detach track_confuse & lane track_same mask_background & wait
}

stage2() {
  for seed in 831 832 833; do
    d=runs/offline/contract_track_detach_seed$seed
    [ -f $d/eraser_leace.pt ] || $P -m kartbridge.eval.track_identity fit --checkpoint $d/policy.pt >> $log 2>&1
  done
  lane erase_none erase_leace & lane erase_random & wait
}

stage3() {
  unseen=$($P -c "from kartbridge.contract import tracks; print(' '.join(tracks('unseen')))")
  guard=$($P -c "from kartbridge.contract import tracks; print(' '.join(tracks('train')[::8]))")
  for run in runs/offline/contract_*_seed83[123]; do
    name=$(basename $run)
    [ -f $run/policy.pt ] || continue
    [ -f runs/studies/q_probe/${name}_unseen.json ] || $P -m kartbridge.eval.q_probe --checkpoint $run/policy.pt \
        --tracks $unseen --output runs/studies/q_probe/${name}_unseen.json > /dev/null 2>&1
    [ -f runs/studies/q_probe/${name}_train.json ] || $P -m kartbridge.eval.q_probe --checkpoint $run/policy.pt \
        --tracks $guard --output runs/studies/q_probe/${name}_train.json > /dev/null 2>&1
    [ -f runs/studies/track_identity/$name.json ] || $P -m kartbridge.eval.track_identity measure \
        --checkpoint $run/policy.pt --output runs/studies/track_identity/$name.json >> $log 2>&1
    note "probes $name done"
  done
}

for stage in ${@:-1 2 3}; do note "stage $stage starts"; stage$stage; note "stage $stage done"; done
