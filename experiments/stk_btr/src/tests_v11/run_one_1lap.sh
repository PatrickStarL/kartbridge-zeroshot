#!/bin/bash
# one recorded STK race, one try: run_one.sh <tag> <track>  (KB_MASK and KB_V10_* come from the environment)
TAG=$1; T=$2
O=/path/to/stk_btr/runs/mask_v11/races/$TAG
FF=/path/to/conda/envs/kart/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
mkdir -p $O
[ -f $O/$T.mp4 ] && grep -q "episodes |" $O/$T.log && exit 0
SUPERTUXKART_ASSETS_DIR=/path/to/proc_tracks_train \
LIBGL_ALWAYS_SOFTWARE=1 MALLOC_ARENA_MAX=2 timeout 1800 /path/to/conda/envs/kart/bin/python -u \
  /path/to/stk_btr/src/eval_stk.py \
  --model ${MODEL:-/path/to/stk_btr/runs/BTR_STK_proc272_road_mask_s0/model_37M.model} \
  --track $T --episodes 1 --laps 1 --rescues 3 --seed ${SEED:-12345} --device cuda --video $O/raw_$T.mp4 > $O/$T.log 2>&1
$FF -y -loglevel error -i $O/raw_$T.mp4 -vf "scale=640:-2" -c:v libx264 -preset fast -crf 32 -pix_fmt yuv420p \
  -movflags +faststart $O/$T.mp4 && rm -f $O/raw_$T.mp4
echo "$TAG $T | $(grep '^ep' $O/$T.log)"
