# Masks and depth as the road reader's input (earlier snapshot)

## Question

What should the road model read: RGB, a segmenter's road masks, frozen DINOv2 features, Depth Anything depth, or a combination? Scored as the pipeline is scored, on the 30 unseen tracks, 20 starts a track, with the main method's teacher and odometry. This study ran from 2026-11-24 to 11-29, before the benchmark's dataset was released; [mask_readers_v2](../mask_readers_v2/README.md) repeats its main question under the benchmark.

## Method

The game was STK 1.5 with pystk2 0.7.4 on an AWS T4. Frames were collected on the 253 training tracks and the 30 unseen tracks, 400 frames each, with geometric masks of the road, the kart and the sky computed from the depth buffer and the centerline. Eight training and two unseen tracks had masks that miss the road under the kart; they were left out wherever true masks are a target or an input.

- **Segmenter.** SegFormer-B0 fine-tuned from the Cityscapes weights, 7000 steps. Two cross-fitted folds give the training tracks' predicted masks; a third model on all training tracks segments the unseen tracks and runs in the closed loop.
- **Road models**, seeds 831 and 832 each, mirror averaging:

| Run | Input |
|---|---|
| `rgb` | RGB frames, from scratch, colour mix, 16 epochs |
| `dino` | Frozen DINOv2 ViT-S/14 at input scale 2, colour mix, 8 epochs |
| `pseg_mix` | Masks from scratch; every training track twice, once with predicted and once with true masks; 16 epochs |
| `fusion` | DINOv2 on RGB, with the predicted masks pooled to its patch grid and joined to its features; 8 epochs |
| `dino_pseg_mix` | The two `dino` and the two `pseg_mix` models, every reading averaged; no training |
| `dapseg_mix` | Depth Anything V2 Small's depth with the masks, 4 channels a frame, from scratch, 16 epochs |
| `fusion_da` | As `fusion`, with the depth in place of the masks |
| `reference_4.29_dinov2` | The four varied road models (`checkpoints/road_varied253_dinov2_seed83*.pt`), as a check that this machine reproduces the pipeline |

The evaluation is the benchmark's 20 starts a track with the main score, run by an earlier version of the pipeline.

## Configs and checkpoints

The scripts, queues and models of this study are not in this repository: they import module paths from before the framework existed and read data that is not released. Only the results are kept. The benchmark's versions of these readers are `configs/road_mask.yaml`, `road_seg_only.yaml`, `road_depth_anything.yaml` and `road_dinov2_depth_anything.yaml`.

## Reproduce

`bash experiments/masks_and_depth_stk15/reproduce.sh tables` recomputes the tables below from the saved per-start reports, in a minute. The closed loops cannot be run again from this repository.

## Results

**Two seeds a reader**, 600 starts, one evaluation each; differences against `dino` are paired on the same draws.

<!-- table stk15_two_seeds: dino_831_832 rgb_831_832 pseg_mix_831_832 fusion_831_832 dino_pseg_mix_831_832 dapseg_mix_831_832 fusion_da_831_832 reference_4.29_dinov2 -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `dino_831_832`: completed | Minus `dino_831_832`: progress |
|---|---|---|---|---|
| `dino_831_832` | 415 [326, 497] | 0.823 [0.725, 0.911] |  |  |
| `rgb_831_832` | 343 [249, 434] | 0.725 [0.605, 0.838] | -72 [-146, +1] | -0.097 [-0.184, -0.014] |
| `pseg_mix_831_832` | 368 [271, 462] | 0.770 [0.660, 0.874] | -47 [-103, +1] | -0.053 [-0.120, +0.002] |
| `fusion_831_832` | 416 [325, 500] | 0.822 [0.724, 0.910] | +1 [-25, +29] | -0.000 [-0.029, +0.028] |
| `dino_pseg_mix_831_832` | 397 [306, 482] | 0.804 [0.701, 0.898] | -18 [-47, +5] | -0.018 [-0.049, +0.008] |
| `dapseg_mix_831_832` | 428 [336, 511] | 0.837 [0.737, 0.924] | +13 [-23, +54] | +0.014 [-0.031, +0.060] |
| `fusion_da_831_832` | 412 [320, 496] | 0.835 [0.743, 0.917] | -3 [-50, +44] | +0.013 [-0.029, +0.058] |
| `reference_4.29_dinov2` | 434 [345, 514] | 0.842 [0.744, 0.925] | +19 [-13, +56] | +0.019 [-0.016, +0.056] |
<!-- /table -->

**Depth beside the masks, against the masks alone:**

<!-- table stk15_vs_masks: pseg_mix_831_832 dapseg_mix_831_832 -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `pseg_mix_831_832`: completed | Minus `pseg_mix_831_832`: progress |
|---|---|---|---|---|
| `pseg_mix_831_832` | 368 [271, 462] | 0.770 [0.660, 0.874] |  |  |
| `dapseg_mix_831_832` | 428 [336, 511] | 0.837 [0.737, 0.924] | +60 [+13, +113] | +0.067 [+0.009, +0.133] |
<!-- /table -->

**Seed 831 alone**, for the spread between seeds:

<!-- table stk15_seed831: dino_831 rgb_831 pseg_mix_831 fusion_831 dapseg_mix_831 fusion_da_831 -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `dino_831`: completed | Minus `dino_831`: progress |
|---|---|---|---|---|
| `dino_831` | 401 [312, 483] | 0.805 [0.703, 0.896] |  |  |
| `rgb_831` | 351 [252, 443] | 0.734 [0.609, 0.849] | -50 [-122, +21] | -0.071 [-0.160, +0.014] |
| `pseg_mix_831` | 372 [281, 460] | 0.776 [0.668, 0.877] | -29 [-82, +17] | -0.028 [-0.095, +0.025] |
| `fusion_831` | 430 [341, 512] | 0.848 [0.756, 0.929] | +29 [+4, +57] | +0.043 [+0.020, +0.067] |
| `dapseg_mix_831` | 420 [334, 499] | 0.826 [0.725, 0.913] | +19 [-22, +60] | +0.021 [-0.026, +0.068] |
| `fusion_da_831` | 406 [314, 491] | 0.816 [0.718, 0.904] | +5 [-41, +44] | +0.011 [-0.040, +0.061] |
<!-- /table -->

- Masks alone fail where no road edge is in view. On metal-island-2 the road is wider than the frame and the lower half of the image is all road: `pseg_mix` completes 3 of 20 starts there, `dino` 19.
- Depth beside the masks closes that gap: 60 more starts than the masks alone, an interval that excludes 0. It completes 18 of 20 on metal-island-2 and 14 on abyss (0 with masks alone).
- No reader differs from `dino` by more than the intervals resolve with two seeds. `fusion` with seed 831 alone is the one exception, and the second seed took it back.
- The four varied road models complete 434 starts here. The earlier report of the same models was 428, on another machine.

**Offline reading** on the 30 unseen tracks (from `results/road/`): the aim point's lateral error in metres, seeds 831 / 832, leaving out metal-island-2, where it is not finite for every reader: `rgb` 2.17 / 2.12, `dino` 1.92 / 1.88, `pseg_mix` 1.83 / 1.81, `fusion` 1.78 / 1.75, `dapseg_mix` 1.76 / 1.75, `fusion_da` 1.96 / 1.85. True masks, on the 27 tracks whose labels are sound, read 1.32 / 1.28: the reading of a perfect segmenter.

**Segmenter** (`results/seg/`): intersection over union of the road, the kart and the sky on tracks each model did not train on, 0.84, 0.82 and 0.74 on the unseen tracks. **Depth Anything** (`results/da/spearman.json`): Spearman correlation with the renderer's depth, median 0.977 over 283 tracks.

## Limits

- An earlier evaluation and collection: the frames, the segmenter's training data and the code differ from the benchmark's. The numbers are not set beside the benchmark's without saying so.
- Two seeds per reader, one evaluation each. Single tracks swing by up to 20 starts between seeds.
- The non-finite aim error on metal-island-2 was not explained.
- The 30 unseen tracks are a development set.

## Files

| Path | What it holds |
|---|---|
| `results/eval/<run>/` | The closed loop, one report per track, with every start's end reason, progress and action counts |
| `results/road/<input>_seed<seed>.json` | Offline scores per unseen track and on the training tracks' held-back frames |
| `results/seg/iou_*.json` | The segmenter's intersection over union per track |
| `results/da/spearman.json` | Depth Anything against the renderer's depth, per track |
| `results/label_checks_*.json`, `results/label_spotcheck/`, `results/camera_check/` | The checks of the geometric labels and of the camera matrix |
| `results/metal_island_2_masks.png` | The predicted and true masks on metal-island-2 |
| `reproduce.sh` | The command above |
