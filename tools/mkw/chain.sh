#!/bin/bash
# The Mario Kart Wii scores as stages, each a function that skips what is done. docs/mario_kart_wii.md explains them.
#   MKW_ROOT=/mnt/d/kartbridge_mkw bash tools/mkw/chain.sh smoke
#   MKW_ROOT=/mnt/d/kartbridge_mkw bash tools/mkw/chain.sh zero_shot references baselines minimap_graph races
# Stages (each word of a line is one), all zero-shot: nothing of Mario Kart Wii is used before the test.
#   smoke                  Luigi Circuit, one start: driving straight, then the pipeline. Five minutes.
#   zero_shot              the comparison protocol: one lap, 5 starts, on the 32 time trials, the pipeline with $MKW_MODELS.
#   references             the same with driving straight and random steering: floors, not baselines.
#   baselines              the same with BTR on pixels trained in STK only, on 3 and on 253 tracks.
#   minimap_graph          the same and one race per track with the minimap planner, a baseline written for this game.
#   policy                 the same with any BTR that reads pixels: MKW_CHECKPOINT, reported as tracks_$MKW_NAME.
#   luigi                  Wii-RL's eight starts of Luigi Circuit among CPU karts.
#   races                  the main score: a three-lap time trial per track under the game's rules (race_rescue_*),
#                          the same with STK's strict rule (race_*), and one VS race per track for the CPU karts' times.
#   cpu_times              VS races again where not every CPU kart finished while ours was followed.
#   routes oracle          diagnostic, privileged: the CPU karts' route from the traced VS races, then the teacher on it.
#   summary                every method with reports, scored as experiments/mario_kart_wii/ reports it (report.py summary).
# Settings, as environment variables:
#   MKW_ROOT      the folder with dolphin0/, game/mkw.iso and the savestates (docs/mario_kart_wii.md); required
#   MKW_INSTANCE  which copy of Dolphin, dolphin<n>/, on port 26400 + n (default 0). Two lanes with different
#                 instances may run the same stages side by side: a job one has claimed is skipped by the other.
#   MKW_MODELS    the road models that drive: final (default), varied, dinov2, baseline or contract (models() below)
#   MKW_CHECKPOINT, MKW_NAME   the stage policy: a checkpoint of kartbridge.rl.train and the name of its reports
#   MKW_OUT       reports (default runs/eval/mkw); MKW_LOG, the one-line-per-job log (default $MKW_OUT/chain.log)
# The reports are tools/mkw/drive.py's; `uv run python tools/mkw/report.py table` reads them all.
cd "$(dirname "$0")/../.."
export PATH=$HOME/.local/bin:$PATH
mkw=${MKW_ROOT:?set MKW_ROOT to the Mario Kart Wii folder (docs/mario_kart_wii.md)}
instance=${MKW_INSTANCE:-0}
port=$((26400 + instance))
base=${MKW_MODELS:-final}
out=${MKW_OUT:-runs/eval/mkw}
logfile=${MKW_LOG:-$out/chain.log}
teacher=checkpoints/btr_geometry_teacher_seed831_600k.pt
# The odometry trained with the camera shift and zoom: another game's camera (experiments/main_method/README.md).
odometry=checkpoints/odometry_pose253_shift_seed831.pt
mkdir -p $out/.claims
log() { echo "$(date '+%m-%d %T') $*" >> $logfile; }
models() {
  case $1 in
    final) echo checkpoints/road_final_280x150_seed83{1,2,3,4}.pt ;;           # a reference, outside the contract
    varied) echo checkpoints/road_varied253_dinov2_seed83{1,2,3,4}.pt ;;       # a reference, outside the contract
    dinov2) echo checkpoints/road_rgb253_combined_dinov2_seed83{1,2,3,4}.pt ;; # DINOv2 on three kinds
    baseline) echo checkpoints/road_rgb253_combined_seed83{1,2,3,4}.pt ;;      # the baseline
    contract) echo runs/road_models/contract/seed83{1,2,3,4}.pt ;;             # the contract's main method, once trained
    e1_*) echo runs/road_models/$1/seed83{1,2}.pt ;;                        # experiments/generated_tracks, outside the contract
    depth_anything|dinov2_depth_anything) echo runs/road_models/$1/seed83{1,2}.pt ;;  # experiments/depth_anything
    *) echo "unknown models: $1" >&2; return 1 ;;
  esac
}
pipe="--controller pipeline --teacher $teacher --mirror --odometry $odometry"
drive="nice -n 19 uv run python tools/mkw/drive.py --mkw-root $mkw --instance $instance --port $port"
read open16 locked16 < <(uv run python -c "
from tools.mkw.states import COURSES, LOCKED
print(','.join(c[4] for c in COURSES), ','.join(n for _, n in LOCKED))")
savs() { echo $1 | tr ',' '\n' | sed 's/$/.sav/' | tr '\n' ' '; }
claim() {   # claim <name>: true if this lane may do the job. The claim names the lane (its Dolphin), so that a lane
            # started again frees the claims it left when it died (free_own_claims below).
  local dir=$out/.claims/$(echo $1 | tr '/' '_')
  mkdir $dir 2>/dev/null && echo $instance > $dir/lane
}
free_own_claims() {
  for lane in $out/.claims/*/lane; do
    [ -f $lane ] && [ "$(cat $lane)" = "$instance" ] && rm -r $(dirname $lane)
  done
  return 0
}
# Run directly without a stage, the file only prints its help and frees nothing.
[ "${BASH_SOURCE[0]}" = "$0" ] && [ $# -eq 0 ] || free_own_claims
run() {     # run <name> <drive.py arguments>: one report, $out/<name>.json, with its films
  local name=$1; shift
  [ -f $out/$name.json ] && return 0
  claim $name || return 1
  mkdir -p $(dirname $out/$name)
  # A second try resumes from the starts the first one finished (drive.py keeps them in <name>.partial.jsonl);
  # Dolphin's link to WSL dropped once and took every lane with it.
  local try
  for try in 1 2; do
    $drive --film-dir $mkw/films --output $out/$name.json "$@" >> $out/$name.log 2>&1 && break
    log "$name failed (try $try); see $out/$name.log"
    [ $try = 2 ] && return 1
    sleep 30
  done
  log "$name: $(tail -1 $out/$name.log)"
}

smoke() {
  $drive --output $out/smoke_straight.json --states TimeTrialStates --savestates luigi_circuit.sav --perturbations 1 \
      --controller straight && \
  $drive --output $out/smoke_$base.json --states TimeTrialStates --savestates luigi_circuit.sav --perturbations 1 \
      --film-dir $mkw/films $pipe --road-model $(models $base)
}
all_tracks() {   # all_tracks <name> <arguments>: the open 16 as tracks_<name>, the locked 16 as tracks_more_<name>
  local name=$1; shift
  run tracks_$name --states TimeTrialStates --savestates $(savs $open16) "$@"
  run tracks_more_$name --states TimeTrialStates --savestates $(savs $locked16) "$@"
}
zero_shot() { all_tracks $base $pipe --road-model $(models $base); }
references() { all_tracks straight --controller straight; all_tracks random --controller random; }
baselines() {   # what the team started from, zero-shot: BTR reading the frames end to end, trained in STK only
  all_tracks btr3 --controller policy --checkpoint checkpoints/btr_rgb_seed831_1100k.pt             # 3 tracks
  all_tracks btr253 --controller policy --checkpoint checkpoints/btr_rgb_clean253_seed831_3000k.pt  # 253 tracks
}
policy() {   # any BTR that reads the frames end to end, trained in STK only
  local checkpoint=${MKW_CHECKPOINT:?set MKW_CHECKPOINT to the policy}
  all_tracks ${MKW_NAME:?set MKW_NAME, the name of its reports} --controller policy --checkpoint $checkpoint
}
minimap_graph() {   # the minimap as a one-way graph (tools/mkw/minimap.py MinimapPlanner): template matching, A*
  all_tracks minimap_graph --controller minimap_graph
  run race_rescue_minimap_graph --states TimeTrialStates --perturbations 1 --race --stall-seconds 15 --controller minimap_graph
}
luigi() { run luigi_$base --states MarioKartSaveStates $pipe --road-model $(models $base); }
race() { run race_$base --states TimeTrialStates --perturbations 1 --race $pipe --road-model $(models $base); }
race_rescue() {   # the main score: the game's own rules. After a fall the game puts the kart back and it drives on;
                  # a race is given up after 15 s without progress. report.py race reads it.
  run race_rescue_$base --states TimeTrialStates --perturbations 1 --race --stall-seconds 15 $pipe \
      --road-model $(models $base)
  log "race_rescue_$base: $(uv run python tools/mkw/report.py race --report $out/race_rescue_$base.json --vs $out/vs_*.json 2>&1 | tail -1)"
}
vs() {   # traced, so that routes can build the CPU karts' route from it
  run vs_$base --states VSStates --perturbations 1 --race --follow 1500 --trace $mkw/traces/vs_$base $pipe \
      --road-model $(models $base)
}
routes() {   # the CPU karts' mean path per track, from the traces of the VS races (tools/mkw/route.py)
  [ -d $mkw/routes ] && [ $(ls $mkw/routes/*.npz 2>/dev/null | wc -l) -ge 32 ] && return 0
  local traces=$(ls -d $mkw/traces/vs_* 2>/dev/null | head -1)
  [ -z "$traces" ] && { log "no traced VS races: run the stage vs first"; return 1; }
  uv run python tools/mkw/route.py build --traces $traces --output $mkw/routes >> $out/routes.log 2>&1
  log "routes: $(ls $mkw/routes/*.npz | wc -l) tracks from $traces"
}
oracle() {   # diagnostic: the teacher on the CPU karts' route with the speed in memory, an upper bound for control
  routes || return 1
  run oracle --states TimeTrialStates --controller oracle --teacher $teacher --routes $mkw/routes
}
summary() {   # every method that has reports, as experiments/mario_kart_wii/ reports them
  local names=""
  for name in $base final contract varied dinov2 baseline oracle btr253 btr3 minimap_graph straight random ${MKW_NAME:-}; do
    [ -f $out/tracks_$name.json ] || [ "$name" = oracle -a -f $out/oracle.json ] || continue
    case " $names " in *" $name "*) ;; *) names="$names $name" ;; esac
  done
  uv run python tools/mkw/report.py summary --reports $out --runs $names --base $base --allow-partial \
      --output $out/summary.json | tee $out/summary.txt
}
races() { race; race_rescue; vs; }
cpu_times() {  # the VS races where not every CPU kart finished while ours was followed (a long track and our kart
               # stalled early): again, our kart standing, followed for 3000 decisions; for report.py race --vs
  local missing
  missing=$(uv run python -c "
import json
es = json.load(open('$out/vs_$base.json'))['episodes']
print(' '.join(e['savestate'] for e in es if sum(t[-1] is not None for t in e['cpu_lap_times'] if t) < 11))")
  [ -n "$missing" ] && run vs_cpu_times --states VSStates --perturbations 1 --race --follow 3000 --controller straight \
      --stall-seconds 2 --savestates $missing
}

# Sourced by a queue script, this file only defines the stages; run directly, it runs the stages named.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  [ $# -eq 0 ] && { sed -n '2,25p' "$0"; exit 1; }
  for stage in "$@"; do
    log "stage $stage starts (Dolphin $instance, models $base)"
    $stage
  done
  log "stages $* are done (Dolphin $instance)"
fi
