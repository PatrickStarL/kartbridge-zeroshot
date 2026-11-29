#!/bin/bash
# Labelled frames with geometric masks in STK 1.5 on qilin's tracks. Run on the cloud machine, inside tmux:
#     tmux new-session -d -s collect "bash ~/kb/cloud/collect_stk15.sh > ~/collect.log 2>&1"
# Status: ~/collect.log (one line per track). Safe to rerun: finished tracks are skipped.
#   1. qilin's add-on tracks (tools/setup/fetch_addons.py, about 5.6 GB) into runs/data/addons/stk-1.5, once.
#   2. His 253 training tracks (configs/btr_geometry_teacher.yaml) and his 30 unseen tracks, STEPS frames each,
#      WORKERS simulator processes side by side, each on its own share of the tracks.
#   A worker that dies (a track that crashes the simulator) is restarted; scripts/seg_collect_stk15.py then skips
#   that track (its .started mark) and goes on.
set -u
export PATH=$HOME/.local/bin:$PATH
Q=~/kb/qilin
STEPS=${STEPS:-400}
WORKERS=${WORKERS:-3}
ROOT=runs/data/addons/stk-1.5
cd $Q
log() { echo "== $(date +%H:%M:%S) $*"; }

if [ ! -f $ROOT/data/stk_config.xml ]; then
  log "fetch add-on tracks"
  uv run --no-sync python tools/setup/fetch_addons.py 2>&1 | tail -n 3
fi
log "$(ls $ROOT/data/tracks | wc -l) tracks in $ROOT"

# Track lists: the training pool, then the unseen ones (written to their own folder).
uv run --no-sync python - <<'EOF'
import json, yaml
from pathlib import Path
train = yaml.safe_load(Path("configs/btr_geometry_teacher.yaml").read_text())["source"]["train_tracks"]
held = json.loads(Path("configs/heldout_addons.json").read_text())["heldout_addons"]
unseen = ["lighthouse", "hacienda", "zengarden", "snowtuxpeak", "scotland", "abyss"] + held
Path("/tmp/train_tracks.txt").write_text("\n".join(train) + "\n")
Path("/tmp/unseen_tracks.txt").write_text("\n".join(unseen) + "\n")
print(len(train), "training tracks,", len(unseen), "unseen tracks")
EOF

worker() {  # worker <list file> <index> <output>
  local list=$1 k=$2 out=$3
  mapfile -t mine < <(awk -v k=$k -v n=$WORKERS 'NR % n == k' $list)
  [ ${#mine[@]} -eq 0 ] && return
  for attempt in 1 2 3 4 5 6 7 8; do
    uv run --no-sync python -u ~/kb/scripts/seg_collect_stk15.py --tracks "${mine[@]}" --steps $STEPS \
      --asset-root $ROOT --output $out 2>&1 | grep --line-buffered -E 'frames,|failed|crashed|Error|Traceback'
    local done_n=$(for t in "${mine[@]}"; do [ -f $out/$t.npz ] || grep -qx "$t" $out/failed.txt 2>/dev/null && echo; done | wc -l)
    [ "$done_n" -ge ${#mine[@]} ] && break
    log "worker $k: restart after a crash (attempt $attempt)"
  done
}

for part in train unseen; do
  out=runs/data/seg_frames_$part
  mkdir -p $out
  log "collect $part tracks, $STEPS frames each, $WORKERS workers"
  for k in $(seq 0 $((WORKERS - 1))); do worker /tmp/${part}_tracks.txt $k $out & done
  wait
  log "$part: $(ls $out/*.npz 2>/dev/null | wc -l) tracks written, failed: $(cat $out/failed.txt 2>/dev/null | tr '\n' ' ')"
done
log "done"
