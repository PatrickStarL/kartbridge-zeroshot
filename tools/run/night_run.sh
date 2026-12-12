#!/bin/bash
# One long training run that survives simulator crashes on third-party tracks: start it, and for as long as
# it has not ended normally, resume it from its last saved checkpoint. The checkpoint is also copied once an hour.
# When the output folder already holds a checkpoint, the run continues from it: after a reboot, rerun the same
# command. With a config that has a larger budget, that is how a finished run is given more steps.
# The run's log (train.log) and the record of its restarts (resumes.log) are kept in its output folder.
# usage: bash tools/run/night_run.sh <config name without .yaml> <seed> <output folder>
#   e.g. bash tools/run/night_run.sh btr_rgb_contract 831 runs/rl/contract_seed831
# Another interpreter: PYTHON=.venv/bin/python bash tools/run/night_run.sh ...
# A distillation run: MODULE=kartbridge.rl.distill CHECKPOINT=student.pt EXTRA="--teacher <policy>" bash tools/run/night_run.sh ...
export PATH=$HOME/.local/bin:$PATH
cd "$(dirname "$0")/../.."
name=$1; seed=$2; out=$3; log=$out/train.log; resumes=$out/resumes.log
module=${MODULE:-kartbridge.rl.train}; checkpoint=${CHECKPOINT:-policy.pt}
# PYTHON overrides the interpreter, e.g. PYTHON=.venv/bin/python where uv's sync would undo a patched package.
python=${PYTHON:-uv run python}
run="$python -m $module --config configs/$name.yaml --seed $seed --output $out $EXTRA"
mkdir -p $out
( while sleep 3600; do cp $out/$checkpoint $out/${checkpoint%.pt}_$(date +%H%M).pt; done ) &
copies=$!
if [ -f $out/$checkpoint ]; then
  # The run stopped with the machine or by hand, not on a track known to crash the simulator, so it keeps every
  # track: --resume leaves out the track named in current_track. A track that does crash is left out below.
  rm -f $out/current_track
  echo "$(date '+%m-%d %T') restarted from the checkpoint" >> $resumes
  start=$(stat -c %s $log 2>/dev/null || echo 0)
  $run --resume >> $log 2>&1
else
  start=0
  $run > $log 2>&1
fi
# The run has ended normally when this invocation wrote "Checkpoint"; a run stopped by hand earlier wrote one too.
ended() { tail -c +$((start + 1)) $log | grep -q "^Checkpoint"; }
for attempt in $(seq 40); do
  ended && break
  [ -f $out/$checkpoint ] || break
  echo "$(date '+%m-%d %T') resume $attempt, died on $(cat $out/current_track)" >> $resumes
  $run --resume >> $log 2>&1
done
kill $copies
