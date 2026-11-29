# Results

What has been measured, under the contract's measures ([CONTRACT.md](CONTRACT.md) section 4). Each line says whether the method is in the contract or a reference, what its number rests on, and the record of the exploration branch `qilin/algo-generalization` that holds the study.

All of these were trained and evaluated on that branch, before this one existed. The numbers below are recomputed from the saved per-track reports with this branch's `stk_algo.eval.report`; the reports are in `results/` (section 4). No method was trained or evaluated again for this branch.

## 1. What is training, and what is not trained yet

No method has been trained under the contract yet. The contract's main method is training now; nothing else on the list below has started. Each line names the config and what it costs; the commands are in [USAGE.md](USAGE.md) sections 4 to 6.

**Training now: the contract's main method** (`configs/road_contract.yaml`, [METHODS.md](METHODS.md)). It started on 2026-11-28 at 21:40 on the cloud machine (`runs/queue/contract_main.sh`, two lanes; [RUN_LOG.md](RUN_LOG.md)). In order:

1. the six kinds of frames, each checked with `stk_algo.data.check` (about 2 to 3 hours);
2. four seeds of road models, two side by side (8 to 9 hours a seed);
3. the 30 unseen tracks with the main score and with the 2 s rule, the two test tracks once, the offline regret, the report (3 to 4 hours).

It is expected to finish on 11-29 in the evening, later if the other project on that machine needs its room. Mario Kart Wii zero-shot follows on the development machine (about an hour). Its result will be record 1.

**Not trained yet**, in the order we plan them. Every ablation compares with the main method on the same collection of the data.

| Task | Config | Seeds | Cost | Needs |
|---|---|---|---|---|
| Pixel BTR under the contract: the ablation of the learner | `configs/btr_rgb_contract.yaml` | 831, 832 | about 17 hours a seed on a T4 | nothing |
| Road models with mirror and colour mix only: the ablation of the augmentations | a recipe as `road_contract.yaml` with `augment: [mirror, color_mix]`, not written yet | 831, 832 | as the main method | the main method's data |
| Road models on `rule`, `own`, `scatter` only: the ablation of the kinds of frames | a recipe as `road_contract.yaml` with three kinds, not written yet | 831, 832 | less than the main method | the main method's data |
| Road models trained from scratch: the ablation of the encoder | a recipe as `road_contract.yaml` with `encoder: impala` and 16 epochs, not written yet | 831, 832 | about 2 hours a seed, an estimate (the rule's frames alone took 40 minutes) | the main method's data |
| The student under the contract | `configs/distill_student.yaml` | 831, 832 | not timed; the first student ran 856k decisions | nothing |
| The offline testbed on the contract's logs, three settings | `configs/offline_global.yaml`, `offline_local.yaml`, `offline_local_contract.yaml` | 831 to 833 | about 15 minutes a run | the kind `rule` |
| The baseline and the DINOv2 road models on three kinds, again on this collection | `configs/road_baseline.yaml`, `configs/road_dinov2_three_kinds.yaml` | 831, 832 each | about an hour and 8 hours a seed, estimates | the main method's data; only if they are to be compared on one collection |

Each closed loop of the table is the 30 unseen tracks (two to three hours), both off-road rules; each method's test tracks are scored once when it is frozen. A road model ablation of two seeds is compared with the main method's seeds 831 and 832 (CONTRACT.md 4.3); one that becomes a final candidate gets seeds 833 and 834.

## 2. STK: the 30 unseen tracks

One evaluation each, main score (leaving the road does not end a start), 600 starts. Intervals are 95%, from redrawing the 30 tracks; "against the baseline" is the paired difference on the same draws. The pipeline methods use the teacher of 600k decisions and four road models of seeds 831 to 834; every other method is one seed (831).

| Method | Contract | Completed starts | Mean progress (laps) | Against the baseline: starts | Against the baseline: progress | Record |
|---|---|---|---|---|---|---|
| Teacher on the true road (privileged, the upper bound of control) | in | 596 [589, 600] | 0.996 [0.985, 1.001] | +169 [+95, +252] | +0.155 [+0.078, +0.245] | [4.19] |
| Baseline: four road models from scratch, three kinds | in, an ablation | 427 [341, 503] | 0.840 [0.747, 0.920] | | | [4.21], [4.24] |
| Four frozen-DINOv2 road models, three kinds | in, an ablation | 456 [373, 530] | 0.864 [0.771, 0.944] | +29 [-45, +106] | +0.024 [-0.049, +0.097] | [4.21] |
| Record 4.29's four (113 extra tracks) | reference | 428 [339, 508] | 0.837 [0.740, 0.921] | +1 [-72, +71] | -0.004 [-0.084, +0.069] | [4.29] |
| The final four (113 extra tracks, 280x150) | reference | 436 [349, 514] | 0.843 [0.747, 0.926] | +9 [-66, +85] | +0.003 [-0.076, +0.081] | [4.34] |
| Pixel BTR on 253 tracks, 3M decisions | reference | 315 [226, 403] | 0.748 [0.653, 0.839] | -112 [-186, -39] | -0.092 [-0.168, -0.015] | [4.21] |
| The first student, 856k decisions | reference | 275 [182, 374] | 0.654 [0.541, 0.769] | -152 [-255, -47] | -0.187 [-0.309, -0.066] | [4.19], [4.21] |

How to read it:

- Reading the road is the bottleneck. On the true road the teacher completes almost every start; every frame-reading method completes 140 to 320 fewer. For the best two, the four DINOv2 road models and the final four, the gaps are -140 [-221, -67] and -160 [-246, -83].
- The four pipeline variants cannot be told apart on these tracks: every difference from the baseline has an interval that includes 0, between about -70 and +100 starts.
- Pixel BTR and the student complete fewer starts than the baseline, and the intervals exclude 0. Both rest on one seed and on fewer augmentations than the contract allows; pixel BTR under the contract has not been trained.
- The intervals are wide because the starts of a track mostly agree: the 600 starts carry about as much information as 40 independent ones (record 4.23). A difference of 20 to 30 starts out of 600 is within the variation of the tracks.

Not copied here: the 2 s rule scores, and the 30-track evaluations of variants that this branch does not keep (records 4.21 to 4.24). Each evaluation was run once; a second run of the same method differs by a few starts (CONTRACT.md 4.1).

## 3. STK: the final test tracks

Scored once, after the method was frozen on the exploration branch (record [4.34]). Twenty starts a track, the `test` panel.

| Method | cornfield_crossing | snowmountain |
|---|---|---|
| The final four (reference) | 13 of 20, mean progress 0.86 | 20 of 20 |
| Baseline | 0 of 20, 0.31 | 20 of 20 |

Two tracks are close to two trials. These tracks are not scored again for these methods; the contract's main method gets its one score when it is frozen.

## 4. Mario Kart Wii, zero-shot

All trained in STK only; nothing of Mario Kart Wii was used before the test. The comparison protocol is one lap from the grid, 5 starts per track, 32 tracks, so 160 starts; intervals redraw the 32 tracks. The race is one three-lap solo time trial per track under the game's rules ([MARIO_KART.md](MARIO_KART.md) section 5). The pipeline uses the odometry trained with the camera shift. One run each, on 2026-11-23 and 11-24.

| Method | Starts that finish a lap | Mean progress | Races finished | Share of the race covered | Time over the CPU karts' median |
|---|---|---|---|---|---|
| The final four (reference) | 45 of 160 [25, 67] | 50% [38, 62] | 6 of 32 | 42% | 1.28 (on the 6) |
| Pixel BTR on 253 tracks (reference) | 11 [2, 24] | 28% [20, 36] | not run | | |
| Original BTR baseline (reference) | 0 | 6% [4, 10] | not run | | |
| Minimap planner (written for this game) | 15 [4, 29] | 27% [18, 37] | 0 of 32 | 15% | |
| Driving straight | 0 | 14% [10, 18] | | | |
| Random steering | 0 | 12% [9, 15] | | | |

Against the final four on the same tracks, pixel BTR on 253 tracks finishes 34 fewer starts [-53, -17] and the minimap planner 30 fewer [-53, -9] (`tools/mkw/report.py compare`). By the game's groups, the final four finish 34 of 80 starts [18, 50] with mean progress 64% [47, 80] on the easier 16, and 11 of 80 [2, 23] with 36% [23, 50] on the harder 16. A second run of the final four on 2026-11-28 finished 48 of 160 starts and 7 races. Record 4.35 of the exploration branch read the failed starts of record 4.29's four: 95% of them fail where a teacher on the CPU karts' route drives on, so they fail at reading the road, mostly at forks, wide roads and edges without a barrier.

## 5. Where the numbers come from

| Folder | What it holds |
|---|---|
| `results/stk_reference/<method>/` | Per track, the policy's 20 starts of the evaluation above, copied with only the fields the report reads; `copied_from` names the original. `report.json` is the report of section 2 |
| `results/mkw_reference/comparison/<method>/` | The Mario Kart Wii comparison protocol's starts |
| `results/mkw_reference/race/` | The races of the final four and of the minimap planner, and the VS races that time the CPU karts |

To recompute section 2:

```bash
R=results/stk_reference
uv run python -m stk_algo.eval.report --base baseline --runs baseline=$R/baseline dinov2_three_kinds=$R/dinov2_three_kinds \
    varied_4_29=$R/varied_4_29 final_280x150=$R/final_280x150 pixel_rl_clean253=$R/pixel_rl_clean253 \
    student_first=$R/student_first teacher_true_road=$R/teacher_true_road
```

and section 4:

```bash
M=results/mkw_reference
uv run python tools/mkw/report.py compare --other $M/comparison/btr253 --base $M/comparison/final
uv run python tools/mkw/report.py race --report $M/race/race_rescue_final.json --vs $M/race/vs_final.json $M/race/vs_cpu_times.json
```

## 6. Records

New studies on this branch are written as records in [records/](records/README.md), each listed here.

| Record | What it is |
|---|---|
| none yet | |

[4.19]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.19-teacher-student.md
[4.21]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.21-offline-regret.md
[4.24]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.24-dynamics-and-game-factors.md
[4.29]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.29-varied-recipe.md
[4.34]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.34-final-road-models.md
