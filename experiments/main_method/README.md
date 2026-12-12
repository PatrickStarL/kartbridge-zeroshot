# The main method: KartBridge

## Question

How does the benchmark's main method score on the 30 unseen SuperTuxKart (STK) tracks, on the two final test tracks and in Mario Kart Wii? Every ablation and variant in [experiments/](../README.md) is compared with it.

## Method

The pipeline separates reading the road from steering on it.

- **Road models** read the last four frames and give the road ahead: five centerline points at 5, 10, 12.5, 20 and 30 m in the kart's frame. The encoder is a frozen DINOv2 ViT-S/14 reading the 140x75 frames scaled up twice, then a 1x1 convolution, a 6x6 max pool and a head of 256, trained with smooth L1 on the ten numbers.
- **Training data.** All six kinds of frames of the dataset release v1 on the 253 training tracks (559,130 frames), all five augmentations, 8 epochs, frames read from disk ([docs/benchmark.md](../../docs/benchmark.md) section 3).
- **Reader.** Four road models, seeds 831 to 834. Each reads the frame stack and its mirror image, and the eight readings are averaged (`kartbridge/pipeline/reader.py`).
- **Speed.** A learned odometry reads the kart's speed from the same frames. In Mario Kart Wii the odometry trained with the camera shift is used, because another game's camera needs it.
- **Teacher.** BTR trained on the true road ahead and the speed, no frames: two fully connected layers of 256, the IQN head, dueling, noisy layers, Munchausen, discount 0.97, reward progress per metre minus a centering term. It was trained on the 253 tracks for 600k decisions, tux only, in about 1.5 hours without rendering. It is frozen.

Nothing privileged is read at test time. The method is the recipe of `configs/road_varied_4_29.yaml` without its 113 reference-only tracks ([road_reader_variants](../road_reader_variants/README.md)).

## Configs and checkpoints

| Part | Config | Checkpoint |
|---|---|---|
| Road models | `configs/road_contract.yaml` | `checkpoints/road_contract_seed83{1,2,3,4}.pt`, without DINOv2's weights, which `torch.hub` downloads |
| Teacher | `configs/btr_geometry_teacher.yaml` | `checkpoints/btr_geometry_teacher_seed831_600k.pt` |
| Odometry, STK | `kartbridge.models.odometry` | `checkpoints/odometry_pose253_seed831.pt` |
| Odometry, Mario Kart Wii | `kartbridge.models.odometry --shift` | `checkpoints/odometry_pose253_shift_seed831.pt` |

## Reproduce

`bash experiments/main_method/reproduce.sh <step>`, from any folder:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the tables below from the saved results | Nothing beyond `uv sync` | A minute |
| `train` | Trains the four road models | The dataset release v1 ([docs/setup.md](../../docs/setup.md) section 4) | 8 to 9 hours a seed on a T4 |
| `evaluate` | The 30 unseen tracks under both off-road rules, and the test tracks | The game data; the tracked road models, or your own through `MODELS` | About 3 hours on a T4, two evaluations side by side |
| `offline` | The offline regret on the rule's frames and on the pipeline's own | The dataset release v1 | Minutes |
| `mkw` | Mario Kart Wii: the comparison protocol and the three-lap races | The game ([docs/mario_kart_wii.md](../../docs/mario_kart_wii.md)) | Hours; not timed as a whole |

## Results

**The 30 unseen tracks.** One evaluation each, main score, 600 starts. Intervals are 95%, from redrawing the 30 tracks; a difference is paired on the same draws. The pipeline methods use four road models of seeds 831 to 834, every other method one seed (831). The other rows are described in [road_reader_variants](../road_reader_variants/README.md) and [baselines](../baselines/README.md).

<!-- table stk_unseen_vs_contract: contract baseline dinov2_three_kinds varied_4_29 final_280x150 pixel_rl_clean253 student_first teacher_true_road -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract`: completed | Minus `contract`: progress |
|---|---|---|---|---|
| `contract` | 438 [351, 517] | 0.859 [0.770, 0.936] |  |  |
| `baseline` | 427 [341, 503] | 0.840 [0.747, 0.920] | -11 [-92, +69] | -0.018 [-0.097, +0.066] |
| `dinov2_three_kinds` | 456 [373, 530] | 0.864 [0.771, 0.944] | +18 [-13, +56] | +0.006 [-0.030, +0.044] |
| `varied_4_29` | 428 [339, 508] | 0.837 [0.740, 0.921] | -10 [-36, +11] | -0.022 [-0.044, -0.004] |
| `final_280x150` | 436 [349, 514] | 0.843 [0.747, 0.926] | -2 [-26, +22] | -0.016 [-0.043, +0.009] |
| `pixel_rl_clean253` | 315 [226, 403] | 0.748 [0.653, 0.839] | -123 [-209, -35] | -0.110 [-0.200, -0.016] |
| `student_first` | 275 [182, 374] | 0.654 [0.541, 0.769] | -163 [-238, -91] | -0.205 [-0.302, -0.113] |
| `teacher_true_road` | 596 [589, 600] | 0.996 [0.985, 1.001] | +158 [+81, +245] | +0.137 [+0.062, +0.225] |
<!-- /table -->

- Against the baseline and every pipeline variant, the completed starts differ by less than the intervals resolve.
- On the true road the teacher completes 158 more starts. That gap is what reading the road still costs.
- The 30 unseen tracks were used to choose this recipe during development, so they are a development set and the score is biased upwards.

**Against the original BTR learner**, the BTR row of the top README: `original` of [mask_readers_v2](../mask_readers_v2/README.md), one seed, trained end to end from pixels on the dataset release v2. Its results are kept as per-track totals, so its progress is exact only to rounding. Main score, the same 600 starts:

<!-- table stk_contract_vs_btr: contract original -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract`: completed | Minus `contract`: progress |
|---|---|---|---|---|
| `contract` | 438 [351, 517] | 0.859 [0.770, 0.936] |  |  |
| `original` | 221 [141, 306] | 0.598 [0.481, 0.714] | -217 [-306, -126] | -0.261 [-0.384, -0.141] |
<!-- /table -->

- The main method completes 217 more starts than the original BTR learner [+126, +306], 36 points of the 600 [+21, +51].
- The two were trained on different releases of the dataset (v1 and v2), which hold the same kinds of frames, collected again.

**The 2 s rule**, where 2 s off the road ends a start, one evaluation:

<!-- table stk_unseen_2s: contract_2s -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract_2s`: completed | Minus `contract_2s`: progress |
|---|---|---|---|---|
| `contract_2s` | 391 [302, 474] | 0.800 [0.701, 0.888] |  |  |
<!-- /table -->

**The final test tracks**, scored once on 2026-11-30, 20 starts each:

<!-- table stk_test: contract_test -->
| Run | Completed, of 40 | Mean progress (laps) | cornfield_crossing | snowmountain |
|---|---|---|---|---|
| `contract_test` | 24 [8, 40] | 0.850 [0.700, 1.001] | 4 of 20, 0.70 | 20 of 20, 1.00 |
<!-- /table -->

The final four scored 13 of 20 (mean progress 0.86) and the baseline 0 of 20 (0.31) on cornfield_crossing ([road_reader_variants](../road_reader_variants/README.md)). Two tracks are close to two trials.

**Offline regret** (`kartbridge.eval.offline_regret`, the four models averaged; lower is better): on the rule's frames 0.095 on the six built-in unseen tracks and 0.106 on the 24 add-on ones; on the pipeline's own frames 0.124 and 0.157. Driving straight: 0.35 on the rule's frames, 0.52 and 0.64 on the pipeline's own. The numbers are in `results/offline_regret/rule.json` and `own.json`, which also give each seed's score, each track's, and the reading errors 5 to 30 m ahead.

**Mario Kart Wii, zero-shot**, one lap from the grid, 5 starts on each of 32 tracks, so 160 starts; intervals redraw the tracks. Other rows are in [mario_kart_wii](../mario_kart_wii/README.md).

<!-- table mkw_vs_contract: contract final varied btr253 minimap_graph -->
| Method | Finish a lap, of 160 | Mean progress (%) | Easier 16, of 80 | Harder 16, of 80 | Minus `contract`: finish | Minus `contract`: progress (points) | Races finished, of 32 | Time over the CPU karts' median |
|---|---|---|---|---|---|---|---|---|
| `contract` | 36 [19, 56] | 49 [38, 60] | 26 [12, 42] | 10 [2, 21] |  |  | 6 (1 after a rescue) | 1.34 (on 6) |
| `final` | 45 [25, 67] | 50 [38, 62] | 34 [18, 50] | 11 [2, 23] | +9 [-5, +25] | +1 [-4, +7] | 6 | 1.28 (on 6) |
| `varied` | 48 [28, 69] | 51 [39, 63] | 33 [17, 50] | 15 [5, 27] | +12 [-2, +26] | +3 [-4, +9] | not run |  |
| `btr253` | 11 [2, 24] | 28 [20, 36] | 10 [1, 22] | 1 [0, 3] | -25 [-41, -11] | -21 [-29, -13] | not run |  |
| `minimap_graph` | 15 [4, 29] | 27 [18, 37] | 13 [3, 26] | 2 [0, 6] | -21 [-41, -3] | -21 [-33, -10] | 0 |  |
<!-- /table -->

## Limits

- One evaluation of each method. A second run of the same method differs by a few starts ([docs/benchmark.md](../../docs/benchmark.md) section 4.1). The other rows were evaluated on other days.
- The 600 starts carry about as much information as 40 independent ones, so the intervals are wide.
- The comparison with `varied_4_29` changes two things at once: the 113 extra tracks and the collection of the frames.
- Mario Kart Wii ran once; the races are one per track.
- Not run: seeds 833 and 834 alone, other teachers, a second evaluation.

## Files

| Path | What it holds |
|---|---|
| `results/stk/contract/` | The 30 unseen tracks, main score, four seeds: one report per track |
| `results/stk/contract_2s/` | The same under the 2 s rule |
| `results/stk/contract_2seeds/` | Seeds 831 and 832 only, the base of two-seed methods |
| `results/stk/contract_test/` | The two final test tracks |
| `results/offline_regret/rule.json`, `own.json` | The offline regret of the four road models, alone and averaged, on the rule's frames and on the pipeline's own, by group and by track |
| `results/training/seed83*.json` | Each road model's training report: the recipe, the training frames, and the reading errors on the training tracks' validation frames and on the six built-in unseen tracks |
| `../mario_kart_wii/results/comparison/contract/`, `../mario_kart_wii/results/race/race_rescue_contract.json` | Mario Kart Wii |
| `reproduce.sh` | The commands above |
