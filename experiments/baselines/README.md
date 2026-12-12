# Baselines and references

## Question

How do methods that read the frames end to end, and the privileged upper bound, score on the 30 unseen tracks beside the [main method](../main_method/README.md)?

## Method

| Run | What it is | Config | Checkpoint | Status |
|---|---|---|---|---|
| `teacher_true_road` | The main method's teacher on the true road ahead and the speed: privileged, the upper bound of control | `configs/btr_geometry_teacher.yaml` | `checkpoints/btr_geometry_teacher_seed831_600k.pt` | In the benchmark, as an upper bound |
| `pixel_rl_clean253` | BTR on the four frames, 253 tracks, 3M decisions: the Impala trunk, IQN, dueling, noisy layers, Munchausen, discount 0.97, progress per metre, and a road head on the encoder as an auxiliary loss. Mirror and colour mix only, tux only | `configs/btr_rgb_clean253.yaml` | `checkpoints/btr_rgb_clean253_seed831_3000k.pt` | A reference: fewer augmentations than the benchmark allows, no other karts, one seed |
| `student_first` | The teacher distilled into a network that reads frames, on the states it drives itself (DAgger, a ring of frames), stopped at 856k of 1.5M decisions. Mirror and colour mix, tux only | `configs/distill_student.yaml` (now with the benchmark's augmentations and conditions) | `checkpoints/student_seed831_856k.pt` | A reference: trained before the benchmark's rules |
| Original BTR | BTR's original learner on three tracks, 1.1M decisions, discount 0.997, progress as a share of the lap, a colour jitter | `configs/btr_rgb.yaml` | `checkpoints/btr_rgb_seed831_1100k.pt` | A reference; scored in Mario Kart Wii only (`btr3`) |

Two pixel BTR configs follow the benchmark and were not trained on release v1: `configs/btr_rgb_contract.yaml` (all five augmentations at update time, the same transform for both observations of a transition, the dataset's karts, delays and opponents, the road head) and `configs/btr_rgb_contract_original.yaml` (the original learner on the same data). The original learner ran on release v2 in [mask_readers_v2](../mask_readers_v2/README.md).

Floors and bounds that need no training: random steering and driving straight (`kartbridge.eval.evaluate --controls random straight`), and the rule on the true road (`--controls oracle`). They take over from the same states as the policy.

## Configs and checkpoints

In the table above. Every checkpoint holds its config, so evaluation needs no config file.

## Reproduce

`bash experiments/baselines/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the table below from the saved results | Nothing beyond `uv sync` | A minute |
| `evaluate` | The 30 unseen tracks with each tracked checkpoint | The game data ([docs/setup.md](../../docs/setup.md) section 2) | Less than a pipeline's two to three hours a run on a T4 |
| `train <run>` | `teacher`, `pixel_rl_clean253`, `pixel_contract`, `pixel_contract_original` or `student`, through `tools/run/night_run.sh`, which resumes after a crash | The game data and kart variants | About 1.5 hours for the teacher; about 17 hours a seed for pixel BTR on a T4 |

## Results

**The 30 unseen tracks**, one evaluation each, main score, 600 starts; differences are paired on the same draws.

<!-- table stk_unseen: baseline teacher_true_road pixel_rl_clean253 student_first contract -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `baseline`: completed | Minus `baseline`: progress |
|---|---|---|---|---|
| `baseline` | 427 [341, 503] | 0.840 [0.747, 0.920] |  |  |
| `teacher_true_road` | 596 [589, 600] | 0.996 [0.985, 1.001] | +169 [+95, +252] | +0.155 [+0.078, +0.245] |
| `pixel_rl_clean253` | 315 [226, 403] | 0.748 [0.653, 0.839] | -112 [-186, -39] | -0.092 [-0.168, -0.015] |
| `student_first` | 275 [182, 374] | 0.654 [0.541, 0.769] | -152 [-255, -47] | -0.187 [-0.309, -0.066] |
| `contract` | 438 [351, 517] | 0.859 [0.770, 0.936] | +11 [-69, +92] | +0.018 [-0.066, +0.097] |
<!-- /table -->

- On the true road the teacher completes almost every start, so reading the road is the bottleneck.
- Pixel BTR and the student complete fewer starts than the baseline pipeline, and the intervals exclude 0. Both rest on one seed and on fewer augmentations than the benchmark allows; pixel BTR under the benchmark has not been trained.
- The original BTR learner on release v2, trained on the 253 tracks, completes 221 of 600 starts [141, 306] ([mask_readers_v2](../mask_readers_v2/README.md)).

Mario Kart Wii scores of `pixel_rl_clean253` (`btr253`), the original BTR on three tracks (`btr3`) and the teacher on the CPU karts' route (`oracle`) are in [mario_kart_wii](../mario_kart_wii/README.md).

## Limits

- One seed and one evaluation each.
- `pixel_rl_clean253` and `student_first` were trained under earlier, narrower conditions than the benchmark's, so their gap to the pipeline is not the learner's alone.
- The scores of random steering and driving straight on the 30 tracks are not in this repository.

## Files

| Path | What it holds |
|---|---|
| `results/stk/<run>/` | The 30 unseen tracks, one report per track, with only the fields the report reads |
| `reproduce.sh` | The commands above |
