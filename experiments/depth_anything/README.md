# Estimated depth as the road model's input

## Question

Does depth estimated by Depth Anything V2 Small, alone or beside DINOv2, read the road better than the main method's RGB through DINOv2, on unseen STK tracks and in Mario Kart Wii?

## Method

Both rows are the [main method](../main_method/README.md) with the encoder changed: every kind of frames of release v1 on the 253 training tracks, all five augmentations, 8 epochs, two seeds (831, 832) averaged with mirror averaging, and the main method's teacher and odometry.

| Run | Encoder | Config |
|---|---|---|
| `depth_anything` | BTR's convolutional trunk from scratch on one depth channel per frame. The colour mix has no colour to change; the overlays are painted on the depth | `configs/road_depth_anything.yaml` |
| `dinov2_depth_anything` | Frozen DINOv2 with the depth beside it: each frame's depth cut into DINOv2's 14-pixel patches, embedded by a trained linear patch embedding and joined to DINOv2's 384 channels | `configs/road_dinov2_depth_anything.yaml` |

In training the road models read depth computed once from the frames (`tools/run/depth_logs.py`, into `runs/data/contract_depth`). In the closed loop they run Depth Anything on the RGB frames. The two paths were checked on the CPU to give the same output (`kartbridge.models.bridges.DepthFrames`).

## Configs and checkpoints

The configs are in the table above. The trained road models are not in this repository.

## Reproduce

`bash experiments/depth_anything/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the tables below from the saved results | Nothing beyond `uv sync` | A minute |
| `train` | The depth of every training log, then two seeds of each recipe | The dataset release v1 | Not timed here |
| `evaluate` | The 30 unseen tracks under both off-road rules for each row | The trained road models, the game data | Two to three hours a run on a T4 |
| `mkw` | Mario Kart Wii, the comparison protocol, for each row | The trained road models and the game | Hours a row |

Depth Anything V2 runs through `transformers`, so every step but `tables` needs it. It is an optional extra of `uv.lock`, version 4.46.3; the script runs Python through `uv run --extra transformers`, which installs it.

## Results

**The 30 unseen tracks, main score**, one evaluation each. By the seed rule of [docs/benchmark.md](../../docs/benchmark.md) section 4.3, a two-seed method is compared with the main method's seeds 831 and 832.

<!-- table stk_unseen_two_seeds: contract_2seeds depth_anything dinov2_depth_anything -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract_2seeds`: completed | Minus `contract_2seeds`: progress |
|---|---|---|---|---|
| `contract_2seeds` | 440 [354, 518] | 0.857 [0.768, 0.936] |  |  |
| `depth_anything` | 263 [170, 357] | 0.654 [0.542, 0.764] | -177 [-259, -98] | -0.203 [-0.288, -0.122] |
| `dinov2_depth_anything` | 440 [359, 513] | 0.837 [0.743, 0.919] | +0 [-25, +30] | -0.020 [-0.041, -0.003] |
<!-- /table -->

**The 2 s rule**, against the main method's four seeds under the same rule:

<!-- table stk_unseen_2s: contract_2s depth_anything_2s dinov2_depth_anything_2s -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract_2s`: completed | Minus `contract_2s`: progress |
|---|---|---|---|---|
| `contract_2s` | 391 [302, 474] | 0.800 [0.701, 0.888] |  |  |
| `depth_anything_2s` | 128 [57, 206] | 0.453 [0.340, 0.572] | -263 [-354, -176] | -0.347 [-0.459, -0.239] |
| `dinov2_depth_anything_2s` | 375 [284, 459] | 0.774 [0.667, 0.870] | -16 [-46, +16] | -0.026 [-0.050, -0.006] |
<!-- /table -->

**Mario Kart Wii, zero-shot**, one lap from the grid, 160 starts, against the main method:

<!-- table mkw_vs_contract: contract depth_anything dinov2_depth_anything -->
| Method | Finish a lap, of 160 | Mean progress (%) | Easier 16, of 80 | Harder 16, of 80 | Minus `contract`: finish | Minus `contract`: progress (points) | Races finished, of 32 | Time over the CPU karts' median |
|---|---|---|---|---|---|---|---|---|
| `contract` | 36 [19, 56] | 49 [38, 60] | 26 [12, 42] | 10 [2, 21] |  |  | 6 (1 after a rescue) | 1.34 (on 6) |
| `depth_anything` | 22 [7, 40] | 37 [27, 48] | 16 [4, 30] | 6 [0, 17] | -14 [-27, -2] | -11 [-17, -5] | not run |  |
| `dinov2_depth_anything` | 45 [27, 65] | 51 [39, 63] | 32 [17, 48] | 13 [4, 24] | +9 [-2, +20] | +3 [-4, +9] | not run |  |
<!-- /table -->

- Depth alone completes 177 fewer STK starts than the main method's two seeds, and 14 fewer Mario Kart Wii starts; both intervals exclude 0.
- DINOv2 with depth beside it completes as many STK starts as the main method's two seeds (440). Its 9 more Mario Kart Wii starts have an interval that includes 0.

## Limits

- Two seeds and one evaluation per row.
- The evaluations ran on three machines with two rendering paths (WSL with D3D12, and EGL). Rendering is not pixel-reproducible between runs in any case ([docs/benchmark.md](../../docs/benchmark.md) section 4.1).
- The 30 unseen tracks are a development set.
- These runs installed `transformers` without a pinned version, and the version they used was not recorded. The lock holds 4.46.3, the version of the segmentation studies.
- The intervals were recomputed here with the benchmark's report. A few bounds differ by 1 to 3 starts from those first written down for these rows.

## Files

| Path | What it holds |
|---|---|
| `results/stk/<run>/`, `results/stk/<run>_2s/` | The 30 unseen tracks under the main score and the 2 s rule, one report per track |
| `results/mkw/<run>/tracks.json` | The 160 Mario Kart Wii starts |
| `reproduce.sh` | The commands above |
