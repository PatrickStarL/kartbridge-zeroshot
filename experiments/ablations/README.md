# Ablations of the main method

## Question

Which layers of the [main method](../main_method/README.md) change its score on the 30 unseen tracks? Each ablation changes one layer and keeps the rest.

## Method

| Ablation | Config | What changes | Status |
|---|---|---|---|
| Kinds of frames | `configs/road_ablation_kinds.yaml` | The baseline's three kinds (`rule`, `own`, `scatter`) instead of six: no other karts, steering delays or opponents | Trained and evaluated: two seeds, main score |
| Augmentations | `configs/road_ablation_augment.yaml` | Mirror and colour mix only, instead of all five | Not trained |
| Encoder | `configs/road_ablation_encoder.yaml` | BTR's convolutional trunk from scratch instead of frozen DINOv2, at the frames' own size, 16 epochs | Not trained |
| Learner | `configs/btr_rgb_contract.yaml`, `configs/btr_rgb_contract_original.yaml` | Pixel BTR trained end to end instead of the pipeline | Not trained on release v1; the original learner ran on release v2 in [mask_readers_v2](../mask_readers_v2/README.md) |

The kinds ablation trains the main method's recipe (frozen DINOv2 ViT-S/14 on the 140x75 frames scaled up twice, all five augmentations, 8 epochs, frames read from disk) on the three kinds of release v1 on the 253 training tracks. Only the kinds differ. Seeds 831 and 832 are averaged as one reader, with the teacher, the mirror and the STK odometry. Following [docs/benchmark.md](../../docs/benchmark.md) section 4.3, a two-seed method is compared with the main method's seeds 831 and 832 (`contract_2seeds`), which were evaluated again as a pair.

## Configs and checkpoints

The configs are in the table above. The kinds ablation's road models are `checkpoints/road_ablation_kinds_seed831.pt` and `seed832.pt`, without DINOv2's weights; the other ablations were not trained. The teacher and the odometry are the main method's.

## Reproduce

`bash experiments/ablations/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the table below from the saved results | Nothing beyond `uv sync` | A minute |
| `train <ablation>` | Two seeds of `configs/road_ablation_<ablation>.yaml`: `kinds`, `augment` or `encoder` | The dataset release v1 | About 6 hours for both seeds side by side on a T4 (kinds) |
| `evaluate <ablation>` | The 30 unseen tracks with the two trained seeds, then the paired report against `contract_2seeds` | The game data; for `kinds` the tracked road models, for the others their trained ones | About 2.5 hours on a T4 |

## Results

**The 30 unseen tracks**, 600 starts, one evaluation each, main score; differences are paired on the same tracks.

<!-- table stk_unseen_two_seeds: contract_2seeds ablation_kinds -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract_2seeds`: completed | Minus `contract_2seeds`: progress |
|---|---|---|---|---|
| `contract_2seeds` | 440 [354, 518] | 0.857 [0.768, 0.936] |  |  |
| `ablation_kinds` | 430 [334, 520] | 0.842 [0.742, 0.932] | -10 [-46, +21] | -0.015 [-0.050, +0.015] |
<!-- /table -->

- The interval of each difference includes 0: on these tracks, the three added kinds do not change the score by more than the intervals resolve.
- The main method's two seeds complete 440 starts, its four 438.

## Limits

- Two seeds of each, one evaluation; a second run of the same method differs by a few starts.
- The added kinds were chosen during development by looking at the 30 unseen tracks, so a difference there is biased towards the main method.
- The added kinds cover other karts, steering delays and opponents. The 30 tracks are scored with tux, no delay and no opponents ([docs/benchmark.md](../../docs/benchmark.md) section 4), so they do not test those conditions. Mario Kart Wii was not run for the ablation.
- Not run for the kinds ablation: the 2 s rule, the test tracks, the offline regret. The augmentation, encoder and learner ablations were not run.

## Files

| Path | What it holds |
|---|---|
| `results/stk/ablation_kinds/` | The 30 unseen tracks, one report per track |
| `results/training/ablation_kinds/seed83*.json` | Each road model's training report: the recipe, the training frames, and the reading errors on the training tracks' validation frames and on the six built-in unseen tracks |
| `../main_method/results/stk/contract_2seeds/` | The base: the main method's seeds 831 and 832 |
| `reproduce.sh` | The commands above |
