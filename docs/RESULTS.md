# Results

What has been measured, under the contract's measures ([CONTRACT.md](CONTRACT.md) section 4). Each line says whether the method is in the contract or a reference, what its number rests on, and the record that holds the study.

The contract's main method was trained and evaluated on this branch (record [qilin-contract-main-method](records/qilin-contract-main-method.md)). Every other method was trained and evaluated on the exploration branch `qilin/algo-generalization`, before this one existed; its numbers are recomputed from the saved per-track reports with this branch's `stk_algo.eval.report`. The reports are in `results/` (section 5).

## 1. What is training, and what is not trained yet

Under the contract, only the main method and its kinds ablation have been trained and evaluated so far (sections 2 to 4). The commands are in [USAGE.md](USAGE.md) sections 4 to 6.

**Done** on the cloud machine ([RUN_LOG.md](RUN_LOG.md)): the main method (`configs/road_contract.yaml`, [METHODS.md](METHODS.md); `runs/queue/contract_main.sh`), four seeds, the 30 unseen tracks with both off-road rules, the test tracks once and the offline regret, with Mario Kart Wii on the development machine (record [qilin-contract-main-method](records/qilin-contract-main-method.md)); the kinds ablation (`configs/road_ablation_kinds.yaml`), two seeds, main score only, against the main method's seeds 831 and 832 (`runs/queue/contract_ablations.sh`; record [qilin-contract-ablation-kinds](records/qilin-contract-ablation-kinds.md)). Their road models, reports and logs: the team's Drive folder `kartbridge_dataset_v1/contract_runs`.

**Handed to the team, in this order.** Each keeps the contract exactly: the 253 tracks, the release v1 where it reads frames, the declared augmentations, the dataset's karts, delays and opponents, two seeds, the same scoring.

| Order | Task | Config and command | Seeds | Cost | Compare with |
|---|---|---|---|---|---|
| 1 | Original BTR under the contract: BTR's learner with no road head; end-to-end baseline | `bash tools/run/night_run.sh btr_rgb_contract_original <seed> runs/rl/contract_original_seed<seed>`; needs the add-on tracks | 831, 832 | about 17 hours a seed on a T4, 3M decisions | the main method's seeds 831 and 832, in both games |
| 2 | Pixel BTR under the contract: row 1 with the road head and the local value target | `bash tools/run/night_run.sh btr_rgb_contract <seed> runs/rl/contract_seed<seed>` | 831, 832 | as row 1 | as row 1 |
| 3 | Road models with mirror and colour mix only, the ablation of the augmentations | `configs/road_ablation_augment.yaml`, as the main method's road models | 831, 832 | about 10.5 hours a seed on a T4, two side by side | the main method's seeds 831 and 832 from the Drive folder |
| 4 | Road models with BTR's trunk trained from scratch instead of the frozen DINOv2, the ablation of the encoder | `configs/road_ablation_encoder.yaml`, as the main method's road models | 831, 832 | not timed; 16 epochs at the frames' own size | the main method's seeds 831 and 832 from the Drive folder |
| 5 | The 2 s rule of the kinds ablation | its road models from the Drive folder, `stk_algo.eval.unseen --offroad-seconds beside` | 831, 832 | two to three hours | the main method's 2 s rule |

**Not trained yet, and not handed out:**

| Task | Config | Seeds | Cost | Needs |
|---|---|---|---|---|
| The student under the contract | `configs/distill_student.yaml` | 831, 832 | not timed; the first student ran 856k decisions | nothing |
| The offline testbed on the contract's logs, three settings | `configs/offline_global.yaml`, `offline_local.yaml`, `offline_local_contract.yaml` | 831 to 833 | about 15 minutes a run | the kind `rule` |
| The baseline and the DINOv2 road models on three kinds, again on this collection | `configs/road_baseline.yaml`, `configs/road_dinov2_three_kinds.yaml` | 831, 832 each | about an hour and 8 hours a seed, estimates | only to compare them on one collection |

Each closed loop is the 30 unseen tracks with both off-road rules (two to three hours); test tracks are scored once, when a method is frozen. A two-seed ablation is compared with the main method's seeds 831 and 832; a final candidate gets 833 and 834 (CONTRACT.md 4.3).

## 2. STK: the 30 unseen tracks

One evaluation each, main score (leaving the road does not end a start), 600 starts. Intervals are 95%, from redrawing the 30 tracks; "against the baseline" is the paired difference on the same draws. The pipeline methods use the teacher of 600k decisions and four road models of seeds 831 to 834; every other method is one seed (831).

| Method | Contract | Completed starts | Mean progress (laps) | Against the baseline: starts | Against the baseline: progress | Record |
|---|---|---|---|---|---|---|
| **The contract's main method**: four frozen-DINOv2 road models, six kinds, five augmentations | **in** | 438 [351, 517] | 0.859 [0.770, 0.936] | +11 [-69, +92] | +0.018 [-0.066, +0.097] | [main](records/qilin-contract-main-method.md) |
| Teacher on the true road (privileged, the upper bound of control) | in | 596 [589, 600] | 0.996 [0.985, 1.001] | +169 [+95, +252] | +0.155 [+0.078, +0.245] | [4.19] |
| Baseline: four road models from scratch, three kinds | in, an ablation | 427 [341, 503] | 0.840 [0.747, 0.920] | | | [4.21], [4.24] |
| Four frozen-DINOv2 road models, three kinds | in, an ablation | 456 [373, 530] | 0.864 [0.771, 0.944] | +29 [-45, +106] | +0.024 [-0.049, +0.097] | [4.21] |
| Record 4.29's four (113 extra tracks) | reference | 428 [339, 508] | 0.837 [0.740, 0.921] | +1 [-72, +71] | -0.004 [-0.084, +0.069] | [4.29] |
| The final four (113 extra tracks, 280x150) | reference | 436 [349, 514] | 0.843 [0.747, 0.926] | +9 [-66, +85] | +0.003 [-0.076, +0.081] | [4.34] |
| Pixel BTR on 253 tracks, 3M decisions | reference | 315 [226, 403] | 0.748 [0.653, 0.839] | -112 [-186, -39] | -0.092 [-0.168, -0.015] | [4.21] |
| The first student, 856k decisions | reference | 275 [182, 374] | 0.654 [0.541, 0.769] | -152 [-255, -47] | -0.187 [-0.309, -0.066] | [4.19], [4.21] |

How to read it:

- Reading the road is the bottleneck. On the true road the teacher completes almost every start; every frame-reading method completes 140 to 320 fewer. For the best two, the four DINOv2 road models and the final four, the gaps are -140 [-221, -67] and -160 [-246, -83].
- The five pipeline variants cannot be told apart from the baseline on these tracks: every difference has an interval that includes 0, between about -70 and +100 starts.
- Record 4.29's four are the main method's recipe with 113 extra tracks: 10 fewer completed starts [-36, +11], mean progress 0.022 lower [-0.044, -0.004]. Their frames also come from another collection.
- Pixel BTR and the student complete fewer starts than the baseline, and the intervals exclude 0. Both rest on one seed and on fewer augmentations than the contract allows; pixel BTR under the contract has not been trained.
- The intervals are wide because the starts of a track mostly agree: the 600 starts carry about as much information as 40 independent ones (record 4.23). A difference of 20 to 30 starts out of 600 is within the variation of the tracks.

The kinds ablation (two seeds) completes 430 of 600 [334, 520]; minus the main method's seeds 831 and 832, -10 starts [-46, +21] and -0.015 progress [-0.050, +0.015] (record [kinds](records/qilin-contract-ablation-kinds.md)). The main method under the 2 s rule completes 391 of 600 starts [302, 474], mean progress 0.800 [0.701, 0.888]. Not copied here: the references' 2 s rule scores and the variants this branch does not keep (records 4.21 to 4.24). Each evaluation ran once; a second run differs by a few starts (CONTRACT.md 4.1).

## 3. STK: the final test tracks

Scored once, after each method was frozen: the final four and the baseline on the exploration branch (record [4.34]), the contract's main method on 2026-11-30. Twenty starts a track, the `test` panel.

| Method | cornfield_crossing | snowmountain |
|---|---|---|
| The final four (reference) | 13 of 20, mean progress 0.86 | 20 of 20 |
| Baseline | 0 of 20, 0.31 | 20 of 20 |
| The contract's main method | 4 of 20, 0.70 | 20 of 20 |

Two tracks are close to two trials. These tracks are not scored again for these methods.

## 4. Mario Kart Wii, zero-shot

All trained in STK only; nothing of Mario Kart Wii was used before the test. The comparison protocol is one lap from the grid, 5 starts per track, 32 tracks, so 160 starts; intervals redraw the 32 tracks. The race is one three-lap solo time trial per track under the game's rules ([MARIO_KART.md](MARIO_KART.md) section 5). The pipeline uses the odometry trained with the camera shift. One run each, from 2026-11-23 to 11-30.

| Method | Starts that finish a lap | Mean progress | Races finished | Share of the race covered | Time over the CPU karts' median |
|---|---|---|---|---|---|
| The final four (reference) | 45 of 160 [25, 67] | 50% [38, 62] | 6 of 32 | 42% | 1.28 (on the 6) |
| The contract's main method, four seeds (in the contract) | 36 of 160 [19, 56] | 49% [38, 60] | 6 of 32 (one after a rescue) | 36% | 1.34 (on the 6) |
| Record 4.29's four (113 extra tracks, reference) | 48 of 160 [28, 69] | 51% [39, 63] | not run | | |
| Pixel BTR on 253 tracks (reference) | 11 [2, 24] | 28% [20, 36] | not run | | |
| Original BTR baseline (reference) | 0 | 6% [4, 10] | not run | | |
| Minimap planner (written for this game) | 15 [4, 29] | 27% [18, 37] | 0 of 32 | 15% | |
| Driving straight | 0 | 14% [10, 18] | | | |
| Random steering | 0 | 12% [9, 15] | | | |
| Oracle: the teacher on the CPU karts' route (privileged, a diagnostic) | 113 [89, 136] | 83% [72, 92] | not run | | |

Against the final four on the same tracks, pixel BTR on 253 tracks finishes 34 fewer starts [-53, -17] and the minimap planner 30 fewer [-53, -9]. By the game's groups, the final four finish 34 of 80 starts [18, 50] with mean progress 64% [47, 80] on the easier 16, and 11 of 80 [2, 23] with 36% [23, 50] on the harder 16. The contract's main method ran once, on 2026-11-29 (`runs/queue/mkw_contract.sh`). On the same 32 tracks it finishes 9 starts fewer than the final four [-25, +5], with mean progress 1 point lower [-7, +4]; 21 more than the minimap planner [3, 41] and 25 more than pixel BTR on 253 tracks [11, 41]. On the easier 16 it finishes 26 of 80 starts [12, 42] with mean progress 60% [46, 74], on the harder 16 10 of 80 [2, 21] with 37% [24, 52]. Record 4.29's four (`comparison/varied/`, the main method's recipe with the 113 extra tracks) finish 12 more than it [-2, +26], mean progress 3 points higher [-4, +9]; in STK the pair differs the other way in mean progress (section 2). A second run of the final four on 2026-11-28 finished 48 of 160 starts and 7 races. Record 4.35 of the exploration branch read the failed starts of record 4.29's four: 95% of them fail where a teacher on the CPU karts' route drives on, so they fail at reading the road, mostly at forks, wide roads and edges without a barrier.

## 5. Where the numbers come from

| Folder | What it holds |
|---|---|
| `results/stk_reference/<method>/` | Per track, the policy's 20 starts of the evaluation above, copied with only the fields the report reads; `copied_from` names the original. `report.json` is the report of section 2 |
| `results/mkw_reference/comparison/<method>/` | The Mario Kart Wii comparison protocol's starts |
| `results/mkw_reference/race/` | The races of the final four, the contract's main method and the minimap planner, and the VS races that time the CPU karts |

To recompute section 2:

```bash
R=results/stk_reference
uv run python -m stk_algo.eval.report --base baseline --runs baseline=$R/baseline dinov2_three_kinds=$R/dinov2_three_kinds \
    varied_4_29=$R/varied_4_29 final_280x150=$R/final_280x150 pixel_rl_clean253=$R/pixel_rl_clean253 \
    student_first=$R/student_first teacher_true_road=$R/teacher_true_road
uv run python -m stk_algo.eval.report --base contract_2seeds --runs contract_2seeds=$R/contract_2seeds ablation_kinds=$R/ablation_kinds
```

and section 4 (`--base contract` gives the comparisons with the main method):

```bash
M=results/mkw_reference; C=$M/comparison
uv run python tools/mkw/report.py summary --reports $C --races $M/race --base final \
    --runs final=$C/final contract=$C/contract varied=$C/varied oracle=$C/oracle btr253=$C/btr253 btr3=$C/btr3 \
    minimap_graph=$C/minimap_graph straight=$C/straight random=$C/random
```

## 6. Records

New studies on this branch are written as records in [records/](records/README.md), each listed here.

| Record | What it is |
|---|---|
| [qilin-contract-main-method](records/qilin-contract-main-method.md) | The contract's main method on the 30 unseen tracks, the test tracks and Mario Kart Wii: no difference from the baseline or the final four that the intervals resolve; 21 to 25 more Mario Kart Wii starts finish a lap than with the minimap planner or pixel BTR |
| [qilin-contract-ablation-kinds](records/qilin-contract-ablation-kinds.md) | The main method on the baseline's three kinds, two seeds: no difference from the main method that the intervals resolve |
| [qingyang-track-erasure-offline](records/qingyang-track-erasure-offline.md) | Track erasure, offline, 3 seeds: no arm agrees with the rule more than its control (-0.9 to -8.0 points) |

[4.19]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.19-teacher-student.md
[4.21]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.21-offline-regret.md
[4.24]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.24-dynamics-and-game-factors.md
[4.29]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.29-varied-recipe.md
[4.34]: https://github.com/PatrickStarL/kartBridge/blob/qilin/algo-generalization/docs/records/4.34-final-road-models.md
