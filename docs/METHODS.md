# Methods

Every method this repository keeps: what it is, which parts of the contract ([CONTRACT.md](CONTRACT.md)) it uses, its config, its checkpoints and its status. The commands are in [USAGE.md](USAGE.md); the numbers are in [RESULTS.md](RESULTS.md). A method is **in the contract** when it trains on the contract's tracks with a subset of its kinds of frames and augmentations, and **a reference** otherwise.

## The pipeline

The pipeline splits driving into reading the road and steering on it. Road models read the last four frames and give the road ahead: five centerline points at 5, 10, 12.5, 20 and 30 m in the kart's frame. The teacher reads those ten numbers and the speed and picks one of the five steering levels. At test time four road models, four training seeds of one recipe, each read the frame stack and its mirror image; the eight readings are averaged (`stk_algo/pipeline/reader.py`). The speed is what a learned odometry reads from the same frames. Nothing privileged is read at test time.

### The parts

| Part | What it is | Config | Checkpoint |
|---|---|---|---|
| Teacher | BTR on the true road ahead and the speed, no frames: two fully connected layers of 256, the IQN head, dueling, noisy layers, Munchausen; discount 0.97, progress per metre minus a centering term. Trained on the 253 tracks, tux only, about 1.5 hours without rendering | `configs/btr_geometry_teacher.yaml` | `checkpoints/btr_geometry_teacher_seed831_600k.pt` (600k decisions, seed 831) |
| Odometry | BTR's convolutional trunk with a head that reads the kart's motion between two decisions and its speed; trained on the kind `karts` | `stk_algo.models.odometry` | `checkpoints/odometry_pose253_seed831.pt` (STK); `odometry_pose253_shift_seed831.pt`, trained with `--shift`, for another game's camera |
| Road model | BTR's convolutional trunk (three Impala blocks, about 0.4M parameters) or a frozen DINOv2 ViT-S/14 with a 1x1 convolution, then a 6x6 max pool and a head of 256; smooth L1 on the ten numbers | a recipe `configs/road_*.yaml` | per method below |

The teacher is also the upper bound of control: on the true road it completes 596 of 600 starts on the unseen tracks (RESULTS.md). The odometry's scale follows the camera: inside STK the odometry without the shift is the more accurate one, and another camera needs both the road models and the odometry trained with the shift (record 4.24).

### Pipeline methods

All use the teacher above and the STK odometry, and differ in their road models only.

| Method | Road model recipe | Kinds of frames | Augmentations | Encoder | Status |
|---|---|---|---|---|---|
| **Contract main method** | `configs/road_contract.yaml` | all six | all five | frozen DINOv2, 140x75 scaled up twice | In the contract. **Training since 2026-11-28** (RESULTS.md section 1): the base every ablation compares with |
| Baseline | `configs/road_baseline.yaml` | `rule`, `own`, `scatter` | mirror, colour mix | trained from scratch | In the contract, as a layer of ablation; `checkpoints/road_rgb253_combined_seed83{1,2,3,4}.pt`, trained on an earlier collection of the same kinds |
| DINOv2 on three kinds | `configs/road_dinov2_three_kinds.yaml` | `rule`, `own`, `scatter` | mirror, colour mix | frozen DINOv2 | In the contract, as a layer of ablation; `checkpoints/road_rgb253_combined_dinov2_seed83*.pt` (record 4.21). Also the collector of `own_traffic` |
| Rule's frames only | `configs/road_rule_only.yaml` | `rule` | mirror, colour mix | trained from scratch | In the contract; `checkpoints/road_rgb253_seed83*.pt`. Kept as the collector of the kind `own`, which it drives with the teacher at 14 m/s |
| Record 4.29's four | `configs/road_varied_4_29.yaml` | all six, plus two kinds on the 113 extra tracks | all five | frozen DINOv2, 140x75 scaled up twice | **Reference**: trained on the 113 extra tracks. `checkpoints/road_varied253_dinov2_seed83*.pt` |
| The final four | `configs/road_final_280x150.yaml` | as record 4.29, collected at 280x150 | all five | frozen DINOv2 at 280x150 | **Reference**: the 113 extra tracks and 280x150 frames. The method both games reported on the exploration branch (record 4.34); `checkpoints/road_final_280x150_seed83*.pt` |

The checkpoints of the DINOv2 road models leave out DINOv2's weights, which `torch.hub` downloads on first use (`tools/setup/slim_checkpoint.py`). Road models on a shared frozen DINOv2 share its pass over each frame.

The contract main method is record 4.29's recipe without the 113 extra tracks. Its ablations change one layer: the kinds of frames (the baseline's three, `configs/road_ablation_kinds.yaml`), the augmentations (mirror and colour mix only, `road_ablation_augment.yaml`), the encoder (from scratch, `road_ablation_encoder.yaml`), or the learner (pixel BTR, below). The kinds ablation ran on 11-30 (record [qilin-contract-ablation-kinds](records/qilin-contract-ablation-kinds.md)); pixel BTR under the contract, the augmentation ablation and the encoder ablation are handed to the team, in that order (RESULTS.md section 1).

## Methods that read frames end to end

| Method | What it is | Config | Status |
|---|---|---|---|
| **Pixel BTR under the contract** | BTR on the four frames: the Impala trunk, IQN, dueling, noisy layers, Munchausen, discount 0.97, progress per metre, a road head on the encoder as an auxiliary loss. All five augmentations at update time, the same transform for both observations of a transition; each episode drives a kart, delay and opponents in the dataset's shares. 3M decisions | `configs/btr_rgb_contract.yaml` | In the contract. **Not trained yet** (RESULTS.md section 1); two seeds. The ablation of the learner against the contract main method |
| **Original BTR under the contract** | BTR's original learner (`configs/btr_rgb.yaml`): discount 0.997, a completed lap ends the value and pays 10, progress as a share of the lap, no road head. Trained on the contract's data: the 253 tracks with placed starts, all five augmentations at update time, each episode a kart, delay and opponents in the dataset's shares. 3M decisions | `configs/btr_rgb_contract_original.yaml` | In the contract. **Not trained yet** (RESULTS.md section 1); two seeds. The fair end-to-end baseline: it differs from the contract's pipeline in the learner only, and `btr_rgb_contract.yaml` adds the road head and the local value target to it |
| Pixel BTR on 253 tracks | The same as it was trained in record 4.21: mirror and colour mix only, tux only | `configs/btr_rgb_clean253.yaml` | Reference: fewer augmentations, no karts or opponents, one seed. `checkpoints/btr_rgb_clean253_seed831_3000k.pt` |
| Original BTR baseline | BTR on three training tracks, 1.1M decisions, discount 0.997, progress per lap fraction, a colour jitter | `configs/btr_rgb.yaml` | Reference: three tracks, another reward. `checkpoints/btr_rgb_seed831_1100k.pt`, the same file as `main`'s `baseline_rgb/ckpt/policy.pt` |
| Pixel BTR with track erasure | Three ways to keep BTR's encoder from naming the training track: a track head whose confusion loss pushes the encoder (`stk_algo/rl/track_adversary.py`), LEACE on a frozen encoder with only the Q head trained again (`stk_algo/rl/track_eraser.py`), and a fixed mask on the far background (`stk_algo/rl/input_mask.py`, `checkpoints/background_keep_140x75.pt`). Each against its control: a head that only watches, the frozen encoder without erasure, as many random directions erased | `configs/offline_local_contract_*.yaml`, `tools/run/erasure_screen.sh` | Screened on the offline testbed, three seeds per arm ([record](records/qingyang-track-erasure-offline.md)): every arm agrees with the rule less than its control on the 30 unseen tracks, so none was taken online. Not trained online; no closed-loop or Mario Kart Wii score |
| Student | The teacher distilled into a network that reads frames, on the states it drives itself (DAgger, a ring of frames). Under the contract: all five augmentations and the dataset's conditions | `configs/distill_student.yaml` | In the contract, not trained yet (RESULTS.md section 1). `checkpoints/student_seed831_856k.pt` is the first student (record 4.19), trained before the contract with mirror and colour mix and tux only: a reference |

## The offline testbed

The BTR learner trained on the logged transitions of the kind `rule` on the 253 tracks, without driving, about 15 minutes a run (`stk_algo/rl/offline.py`). A change to the Q-function or the learner gets a reading here before an online run. Read its policies with `stk_algo.eval.q_probe` on the unseen tracks' frames, not by driving them.

| Setting | Config | What it is |
|---|---|---|
| Global targets | `configs/offline_global.yaml` | The learner as BTR has it: discount 0.997, progress per lap fraction, a completed lap ends the value |
| Local targets | `configs/offline_local.yaml` | Discount 0.97, progress per metre, a completed lap does not end the value: the targets of the teacher and the pixel runs |
| Local targets under the contract | `configs/offline_local_contract.yaml` | Local targets with the five augmentations and the road head |

Record 4.12 ran the global and local settings, and the local one with the mirror and the colour mix, on the logs of 13 built-in tracks, three seeds each. None has been run on the contract's logs.

## References and baselines for scoring

| Name | What it is | Where |
|---|---|---|
| Random steering, driving straight | Floors: they take over from the same states as the policy | `stk_algo.eval.evaluate --controls random straight` |
| The rule on the true road | Pure pursuit toward the true aim point: privileged, an upper bound for a rule | `stk_algo.eval.evaluate --controls oracle` |
| The teacher on the true road | The upper bound of control | `stk_algo.eval.evaluate --checkpoint checkpoints/btr_geometry_teacher_seed831_600k.pt` |
| Minimap planner | Mario Kart Wii only: a controller written for that game. It finds our icon on the minimap, thins the minimap's track to a one-way graph and routes on it with A* | `tools/mkw/minimap.py`, [MARIO_KART.md](MARIO_KART.md) |

## Not kept

The exploration branch `qilin/algo-generalization` holds everything else, with its records: path models, route-graph labels, AI-driven collections, generated tracks and retextured tracks (records 4.36 to 4.39); exploring a lap and hindsight labels (4.26 to 4.28, 4.32, 4.33); teachers with a brake, misread roads, kart dynamics, road widths or a read road (4.21, 4.23, 4.24, 4.39); keypoints, attention pooling and occlusion (4.21, 4.25, 4.30); the probes of hard frames, memory and turning (4.22, 4.24, 4.28); depth input (4.7); and Mario Kart Wii's calibration, adaptation, oracle and failure analysis (4.35).
