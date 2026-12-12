#!/bin/bash
# one recorded STK race, one try: run_one.sh <tag> <track>  (KB_MASK and KB_V10_* come from the environment)
TAG=$1; T=$2
K=${K:-$(cd "$(dirname "$0")/.." && pwd)}
O=${O:-$K/../runs/mask_v11/races/$TAG}
FF=${FFMPEG:-ffmpeg}
mkdir -p $O
[ -f $O/$T.mp4 ] && grep -q "episodes |" $O/$T.log && exit 0
SUPERTUXKART_ASSETS_DIR=${TRACKS:?set TRACKS to the folder of generated training tracks} \
LIBGL_ALWAYS_SOFTWARE=1 MALLOC_ARENA_MAX=2 timeout 1800 ${PY:-python} -u \
  $K/eval_stk.py \
  --model ${MODEL:-$K/../runs/BTR_STK_proc272_road_mask_s0/model_37M.model} \
  --track $T --episodes 1 --laps 1 --rescues 3 --seed ${SEED:-12345} --device cuda --video $O/raw_$T.mp4 > $O/$T.log 2>&1
$FF -y -loglevel error -i $O/raw_$T.mp4 -vf "scale=640:-2" -c:v libx264 -preset fast -crf 32 -pix_fmt yuv420p \
  -movflags +faststart $O/$T.mp4 && rm -f $O/raw_$T.mp4
echo "$TAG $T | $(grep '^ep' $O/$T.log)"
