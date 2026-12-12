# Road reader variants

## Question

Do the road models' encoder, kinds of frames, extra tracks or frame size change how often the pipeline completes the unseen tracks? Four pipelines differ from the [main method](../main_method/README.md) in their road models only.

## Method

All four use the main method's teacher and STK odometry, four road models of seeds 831 to 834, and mirror averaging.

| Run | Road model recipe | Kinds of frames | Augmentations | Encoder | Status |
|---|---|---|---|---|---|
| `baseline` | `configs/road_baseline.yaml` | `rule`, `own`, `scatter` | mirror, colour mix | BTR's convolutional trunk (three Impala blocks, about 0.4M parameters), from scratch | In the benchmark, as a layer of ablation; trained on an earlier collection of the same kinds |
| `dinov2_three_kinds` | `configs/road_dinov2_three_kinds.yaml` | `rule`, `own`, `scatter` | mirror, colour mix | Frozen DINOv2 | In the benchmark, as a layer of ablation; also the collector of the kind `own_traffic` |
| `varied_4_29` | `configs/road_varied_4_29.yaml` | All six, plus two kinds on 113 extra tracks | All five | Frozen DINOv2, 140x75 scaled up twice | A reference: trained on the 113 extra tracks |
| `final_280x150` | `configs/road_final_280x150.yaml` | As `varied_4_29`, collected at 280x150 | All five | Frozen DINOv2 at 280x150 | A reference: the 113 extra tracks and 280x150 frames |

`configs/road_rule_only.yaml` (the rule's frames only, from scratch) is kept as the collector of the kind `own`, which it drives with the teacher at 14 m/s. It was not evaluated here.

## Configs and checkpoints

| Run | Checkpoints |
|---|---|
| `baseline` | `checkpoints/road_rgb253_combined_seed83{1,2,3,4}.pt` |
| `dinov2_three_kinds` | `checkpoints/road_rgb253_combined_dinov2_seed83{1,2,3,4}.pt` |
| `varied_4_29` | `checkpoints/road_varied253_dinov2_seed83{1,2,3,4}.pt` |
| `final_280x150` | `checkpoints/road_final_280x150_seed83{1,2,3,4}.pt` |
| `rule_only` (collector) | `checkpoints/road_rgb253_seed83{1,2,3,4}.pt` |

The DINOv2 checkpoints leave out DINOv2's weights; `torch.hub` downloads them on first use.

## Reproduce

`bash experiments/road_reader_variants/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the table below from the saved results | Nothing beyond `uv sync` | A minute |
| `evaluate` | The 30 unseen tracks with each tracked set of four road models | The game data ([docs/setup.md](../../docs/setup.md) section 2) | Two to three hours a run on a T4, more with DINOv2 |
| `train` | Trains the four road models of one recipe: `train <recipe>`, e.g. `train road_baseline` | The dataset release v1; `varied_4_29` and `final_280x150` also need their reference-only frames ([docs/setup.md](../../docs/setup.md) section 4) | About 40 minutes a seed from scratch, 8 to 9 hours with DINOv2, on a T4 |

## Results

**The 30 unseen tracks**, one evaluation each, main score, 600 starts; intervals redraw the tracks, differences are paired.

<!-- table stk_unseen: baseline dinov2_three_kinds varied_4_29 final_280x150 contract teacher_true_road -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `baseline`: completed | Minus `baseline`: progress |
|---|---|---|---|---|
| `baseline` | 427 [341, 503] | 0.840 [0.747, 0.920] |  |  |
| `dinov2_three_kinds` | 456 [373, 530] | 0.864 [0.771, 0.944] | +29 [-45, +106] | +0.024 [-0.049, +0.097] |
| `varied_4_29` | 428 [339, 508] | 0.837 [0.740, 0.921] | +1 [-72, +71] | -0.004 [-0.084, +0.069] |
| `final_280x150` | 436 [349, 514] | 0.843 [0.747, 0.926] | +9 [-66, +85] | +0.003 [-0.076, +0.081] |
| `contract` | 438 [351, 517] | 0.859 [0.770, 0.936] | +11 [-69, +92] | +0.018 [-0.066, +0.097] |
| `teacher_true_road` | 596 [589, 600] | 0.996 [0.985, 1.001] | +169 [+95, +252] | +0.155 [+0.078, +0.245] |
<!-- /table -->

- No variant differs from the baseline by more than the intervals resolve: the intervals of the differences reach from -72 to +106 starts.
- Reading the road is the bottleneck. On the true road the teacher completes 596 starts; `dinov2_three_kinds` and `final_280x150` complete 140 and 160 fewer.
- `varied_4_29` is the main method's recipe with 113 extra tracks. Its frames also come from another collection. Against the main method it completes 10 fewer starts [-36, +11], and its mean progress is 0.022 lower [-0.044, -0.004] ([main_method](../main_method/README.md)).

**The final test tracks**, scored once after each method was frozen: `final_280x150` 13 of 20 starts on cornfield_crossing (mean progress 0.86) and 20 of 20 on snowmountain; `baseline` 0 of 20 (0.31) and 20 of 20. These per-start reports are not in this repository.

Mario Kart Wii scores of `final_280x150` (`final`) and `varied_4_29` (`varied`) are in [mario_kart_wii](../mario_kart_wii/README.md).

## Limits

- One evaluation each, on other days; a second run differs by a few starts.
- The 30 unseen tracks were used to choose among these variants, so they are a development set.
- `baseline` was trained on an earlier collection of its kinds, not on the release v1.

## Files

| Path | What it holds |
|---|---|
| `results/stk/<run>/` | The 30 unseen tracks, one report per track, with only the fields the report reads |
| `reproduce.sh` | The commands above |
