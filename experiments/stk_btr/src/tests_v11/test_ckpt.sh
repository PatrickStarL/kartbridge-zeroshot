#!/bin/bash
# test one checkpoint of BTR_STK_v11_cap15_s0 at cap 15, item button off: success = 1 lap, up to 3 resets when stuck.
# 10 STK tracks then 6 Mario Kart tracks, one race each, one at a time.
# usage: test_ckpt.sh <model file, e.g. model_8M.model> <tag, e.g. new_2M>
R=/path/to/rl_learning/project; K=$R/kartbridge; PY=/path/to/conda/envs/kart/bin/python
M=$R/runs/BTR_STK_v11_cap15_s0/$1; TAG=$2
export KB_MASK=v11 KB_NO_FIRE=1
for t in proc_1244 proc_1005 proc_1139 proc_1290 proc_1427 cornfield_crossing lighthouse zengarden scotland hacienda; do
  MODEL=$M bash $R/runs/btr_dash/run_one_1lap.sh $TAG $t
done
O=$R/runs/mkw/v11/$TAG; mkdir -p $O
LP_NUM_THREADS=3 $PY -u $K/mkw/run_mkw.py --tracks luigi_circuit,moo_moo_meadows,mushroom_gorge,dk_summit,coconut_mall,n64_mario_raceway \
  --mask v11 --hud 0 --out $O --port 26440 --model $M --resets 3 --laps_target 1 > $O/run.log 2>&1
echo "test $TAG done: $(ls $O/*.json 2>/dev/null | wc -l)/6 MKW"
