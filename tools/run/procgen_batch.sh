#!/bin/bash
# Generate procedural STK tracks in parallel, then load-check every one of them in pystk2.
#
#   bash tools/run/procgen_batch.sh                     # v3, pv3_00000..pv3_01011 (1000 train + 12 validation)
#   N=24 JOBS=2 bash tools/run/procgen_batch.sh         # quick test: pv3_00000..pv3_00023
#   GEN=v2 PREFIX=pe bash tools/run/procgen_batch.sh    # v2 tracks (kartbridge.procgen.v1 --edges 1)
#   GEN=v1 PREFIX=proc bash tools/run/procgen_batch.sh  # v1 tracks
#
# Tracks go to $OUT (default: pystk2's own track folder, so `pystk2.list_tracks()` finds them).
# The load check writes OK/CRASH per track to $OUT/../${PREFIX}_loadcheck.txt; train only if crash=0.
set -u
cd "$(dirname "$0")/../.."
PY=${PYTHON:-uv run python}
LOGS=${LOGS:-runs/procgen}; mkdir -p "$LOGS"
GEN=${GEN:-v3}
N=${N:-1012}
START=${START:-0}
JOBS=${JOBS:-3}
OUT=${OUT:-$HOME/.cache/PySuperTuxKart2/1.5/data/tracks}
case $GEN in
  v3) PREFIX=${PREFIX:-pv3}; CMD="$PY -m kartbridge.procgen.v3";;
  v2) PREFIX=${PREFIX:-pe};  CMD="$PY -m kartbridge.procgen.v1 --edges 1";;
  v1) PREFIX=${PREFIX:-proc}; CMD="$PY -m kartbridge.procgen.v1";;
  *) echo "GEN must be v1, v2 or v3"; exit 1;;
esac

# 1. generate, split into JOBS contiguous chunks (each track is seeded by its index, so chunking does not matter)
per=$(( (N + JOBS - 1) / JOBS ))
for ((j = 0; j < JOBS; j++)); do
  a=$((START + j * per)); n=$(( per < START + N - a ? per : START + N - a ))
  [ $n -gt 0 ] || continue
  $CMD --prefix $PREFIX --start $a --n $n --out "$OUT" > "$LOGS/${PREFIX}_gen_$a.log" 2>&1 &
done
wait
echo "generated: $(ls -d "$OUT"/${PREFIX}_* | wc -l) ${PREFIX}_* tracks in $OUT"

# 2. load check: one pystk2 process per chunk; after a crash the chunk restarts after the crashing track
scan() {
  local a=$1 b=$2 R=$LOGS/${PREFIX}_scan_$1.res i=$1 last n
  : > $R
  while [ $i -lt $b ]; do
    timeout 900 $PY -m kartbridge.procgen.load_check $(seq $i $((b - 1)) | awk -v p=$PREFIX '{printf "%s_%05d ", p, $1}') 2>/dev/null \
      | grep -E "^(START|OK)" > $LOGS/${PREFIX}_scan_$a.cur
    grep "^OK" $LOGS/${PREFIX}_scan_$a.cur >> $R
    last=$(tail -1 $LOGS/${PREFIX}_scan_$a.cur)
    case "$last" in
      START*) n=${last#START }; echo "CRASH $n" >> $R; i=$((10#${n#${PREFIX}_} + 1));;
      *) i=$b;;
    esac
  done
}
rm -f $LOGS/${PREFIX}_scan_*.res $LOGS/${PREFIX}_scan_*.cur
per=$(( (N + 3) / 4 ))
for ((j = 0; j < 4; j++)); do
  a=$((START + j * per)); b=$(( a + per < START + N ? a + per : START + N ))
  [ $a -lt $b ] && scan $a $b &
done
wait
RES="$OUT/../${PREFIX}_loadcheck.txt"
cat $LOGS/${PREFIX}_scan_*.res > "$RES"
echo "load check: ok=$(grep -c ^OK "$RES") crash=$(grep -c ^CRASH "$RES")  ($RES)"
grep ^CRASH "$RES" | head
