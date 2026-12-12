# Road readers with segmentation masks (release v2)

## Question

Does giving the road model segmentation masks of the road, the kart, the other karts and the sky help it read the road on unseen tracks? And how does the original BTR learner, trained end to end on the same data, compare?

## Method

Five readers, all trained on the dataset release v2: the six kinds of frames collected again with their masks ([docs/benchmark.md](../../docs/benchmark.md) section 3.1). Readers 1, 2, 4 and 5 feed the main method's teacher with the STK odometry, and average the road models of seeds 831 and 832 with mirror averaging.

| Run | Reader | Config |
|---|---|---|
| `mask` | BTR's convolutional trunk from scratch on the four RGB frames and the segmenter's masks beside them | `configs/road_mask.yaml` |
| `scratch` | The same trunk on the RGB frames alone, same kinds, augmentations and epochs: the control of `mask` | `configs/road_scratch.yaml` |
| `original` | The original BTR learner trained end to end on the frames, no road reading: the 253 tracks with placed starts, the dataset's karts, delays and opponents, all five augmentations | `configs/btr_rgb_contract_original.yaml` |
| `seg_only` | The masks alone, without the RGB frames | `configs/road_seg_only.yaml` |
| `dinov2` | The main method's recipe, frozen DINOv2 on RGB | `configs/road_contract.yaml` |

The masks are computed from the frames at run time by a frozen segmenter, SegFormer-B0 from the Cityscapes weights, trained on the benchmark's training tracks alone (`configs/seg_contract.yaml`, `kartbridge.models.segmenter_train`). It is cross-fitted: while a road model trains, each training track's masks come from a segmenter that never saw that track. The observation is still the four RGB frames, so this changes the reader, not the data ([docs/benchmark.md](../../docs/benchmark.md) section 5).

`original` has one model, seed 831, without mirror averaging. Its last stage trained on 251 tracks, because sand-road-way and chemisay crashed the simulator.

## Configs and checkpoints

The configs are in the table above. The trained road models, the segmenters and the BTR policy are not in this repository.

## Reproduce

`bash experiments/mask_readers_v2/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the tables below from `results/per_track.csv` | Nothing beyond `uv sync` | A minute |
| `train` | The segmenters, then two seeds of each road model recipe, then the original BTR | The dataset release v2 | Not timed as a whole; pixel BTR is about 17 hours a seed on a T4 |
| `evaluate` | The 30 unseen tracks with both off-road rules for each reader, and the offline regret | The trained models, the game data | Two to three hours a run on a T4 |

The segmenters are SegFormer models, so every step but `tables` needs `transformers`. It is an optional extra of `uv.lock`, version 4.46.3, the one this study ran with; the script runs Python through `uv run --extra transformers`, which installs it.

## Results

**The 30 unseen tracks, main score**, one evaluation each, 600 starts; differences against `scratch` are paired on the same draws.

<!-- table stk_mask_readers: scratch mask seg_only dinov2 original -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `scratch`: completed | Minus `scratch`: progress |
|---|---|---|---|---|
| `scratch` | 381 [297, 462] | 0.798 [0.699, 0.889] |  |  |
| `mask` | 412 [324, 495] | 0.810 [0.709, 0.902] | +31 [-27, +93] | +0.013 [-0.058, +0.094] |
| `seg_only` | 384 [285, 477] | 0.788 [0.680, 0.890] | +3 [-66, +75] | -0.010 [-0.095, +0.079] |
| `dinov2` | 446 [360, 524] | 0.853 [0.754, 0.936] | +65 [-11, +139] | +0.055 [-0.035, +0.144] |
| `original` | 221 [141, 306] | 0.598 [0.481, 0.714] | -160 [-236, -84] | -0.200 [-0.300, -0.105] |
<!-- /table -->

**The 2 s rule:**

<!-- table stk_mask_readers_2s: scratch mask seg_only dinov2 original -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `scratch`: completed | Minus `scratch`: progress |
|---|---|---|---|---|
| `scratch` | 265 [175, 357] | 0.666 [0.556, 0.773] |  |  |
| `mask` | 336 [236, 430] | 0.732 [0.616, 0.840] | +71 [-5, +147] | +0.066 [-0.024, +0.159] |
| `seg_only` | 320 [219, 415] | 0.724 [0.607, 0.834] | +55 [-21, +129] | +0.058 [-0.032, +0.152] |
| `dinov2` | 366 [269, 457] | 0.774 [0.664, 0.874] | +101 [+16, +185] | +0.107 [+0.004, +0.206] |
| `original` | 134 [67, 206] | 0.461 [0.344, 0.582] | -131 [-203, -65] | -0.205 [-0.309, -0.106] |
<!-- /table -->

**Masks alone against masks beside RGB**, main score and 2 s rule:

<!-- table stk_masks_vs_seg_only: mask seg_only -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `mask`: completed | Minus `mask`: progress |
|---|---|---|---|---|
| `mask` | 412 [324, 495] | 0.810 [0.709, 0.902] |  |  |
| `seg_only` | 384 [285, 477] | 0.788 [0.680, 0.890] | -28 [-60, -1] | -0.022 [-0.058, +0.006] |
<!-- /table -->

<!-- table stk_masks_vs_seg_only_2s: mask seg_only -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `mask`: completed | Minus `mask`: progress |
|---|---|---|---|---|
| `mask` | 336 [236, 430] | 0.732 [0.616, 0.840] |  |  |
| `seg_only` | 320 [219, 415] | 0.724 [0.607, 0.834] | -16 [-42, +6] | -0.008 [-0.035, +0.018] |
<!-- /table -->

- Masks beside RGB (`mask`) do not differ from RGB alone (`scratch`) by more than the intervals resolve, under either rule.
- The original BTR learner completes 160 fewer starts than `scratch` [-236, -84], with the same data and augmentations.
- `dinov2` completes 101 more starts than `scratch` under the 2 s rule [16, 185]; under the main score the interval includes 0.
- `dinov2` here is the main method's recipe on release v2. It cannot be set directly beside the 440 of 600 that the same recipe's seeds 831 and 832 completed on release v1, because the two releases are different collections of frames.

**Offline regret** (`kartbridge.eval.offline_regret`, the two seeds as one reader; lower is better). Driving straight has a regret of 0.347 to 0.670 on these groups. `original` gives no road reading, so it has no regret.

| Run | Rule's frames: 6 built-in unseen | Rule's frames: 24 add-on unseen | Rule's frames: training tracks, validation part | Own frames: 6 built-in unseen | Own frames: 24 add-on unseen | Own frames: training tracks, validation part |
|---|---|---|---|---|---|---|
| `mask` | 0.078 | 0.133 | 0.132 | 0.143 | 0.158 | 0.176 |
| `scratch` | 0.101 | 0.137 | 0.151 | 0.134 | 0.219 | 0.212 |
| `seg_only` | 0.088 | 0.133 | 0.128 | 0.156 | 0.167 | 0.172 |
| `dinov2` | 0.087 | 0.117 | 0.126 | 0.132 | 0.201 | 0.153 |

## Limits

- Release v2, not v1: these numbers are not set beside the other experiments' without saying so.
- Two seeds a road model, one seed for `original`, one evaluation each.
- The 30 unseen tracks are a development set.
- `seg_only`'s main-score evaluation shared one GPU with `dinov2`'s training. The closed loop steps in lockstep, so the decisions are unaffected; only the wall-clock time grew.
- Mario Kart Wii was not run for these readers.

## Files

| Path | What it holds |
|---|---|
| `results/per_track.csv` | One row per rule, reader and track: the starts, the completed starts, the mean highest progress and the count of each end reason |
| `results/offline_regret.csv` | Regret and agreement per seed and for the two seeds together, on the rule's and the pipeline's own frames, for three groups of tracks, with the regret of driving straight and of the teacher at 14 m/s |
| `results/paired_report/` | The printed output of `kartbridge.eval.report` at the time: `five_*.txt` against `scratch`, `mask_vs_seg_only_*.txt` against `mask` |
| `reproduce.sh` | The commands above |
