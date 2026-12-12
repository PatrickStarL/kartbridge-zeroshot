#!/bin/bash
# Reproduce experiments/wiirl_btr_road_mask, a separate project with its own environment (SETUP.md).
# usage: bash experiments/wiirl_btr_road_mask/reproduce.sh single <track>|multi|road_mask|test <model file>
#   single <track>  single-track BTR on grayscale frames, e.g. lighthouse
#   multi           one BTR on 4 tracks with depth and DINOv2 features (B2), then 10 races on 6 tracks
#   road_mask       the road-mask BTR on the generated tracks: TRACK_LIST names a file of track names, one per line,
#                   and TRACKS the folder that holds them (SUPERTUXKART_ASSETS_DIR); see experiments/generated_tracks
#   test <model>    the road-mask BTR's test on 10 STK and 6 Mario Kart tracks, e.g. model_40M.model
# Runs go to experiments/wiirl_btr_road_mask/runs/. PY picks the interpreter (default: python of the conda env).
set -euo pipefail
K=$(cd "$(dirname "$0")/src" && pwd)
PY=${PY:-python}
export K PY

case ${1:-} in
  single)
    track=${2:?name a track, e.g. lighthouse}
    $PY $K/train_stk.py --track $track --obs gray --steps 5000000 --name BTR_STK_${track}_gray_k1_s0
    bash $K/cross_eval.sh $K/../runs/BTR_STK_${track}_gray_k1_s0
    ;;
  multi)
    $PY $K/train_stk.py --track lighthouse,zengarden,hacienda,scotland --obs depth_da_dino --steps 6000000 \
        --name BTR_STK_multi4_depth_da_dino_k1_s0
    bash $K/final_eval.sh $K/../runs/BTR_STK_multi4_depth_da_dino_k1_s0 b2 \
        lighthouse zengarden hacienda scotland snowmountain olivermath
    ;;
  road_mask)
    : "${TRACK_LIST:?set TRACK_LIST to a file of generated track names}" "${TRACKS:?set TRACKS to their folder}"
    KB_MASK=v11 SUPERTUXKART_ASSETS_DIR=$TRACKS $PY $K/train_stk.py --track @$TRACK_LIST --obs road_mask \
        --steps 10000000 --speed_cap 15 --speed_cap_range 12,18 --no_fire 1 --max_mem_size 131072 \
        --name BTR_STK_v11_cap15_s0
    ;;
  test)
    bash $K/tests_v11/test_ckpt.sh ${2:?name a checkpoint file, e.g. model_40M.model} test
    ;;
  *)
    sed -n '2,9p' "$0"; exit 2 ;;
esac
