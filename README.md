# KartBridge: zero-shot driving from SuperTuxKart to Mario Kart Wii

[![tests](https://github.com/PatrickStarL/kartbridge-zeroshot/actions/workflows/tests.yml/badge.svg)](https://github.com/PatrickStarL/kartbridge-zeroshot/actions/workflows/tests.yml)

<p align="center"><img src="docs/media/mkw_lap.gif" width="480" alt="KartBridge drives one lap of Mario Circuit in Mario Kart Wii"></p>

*A KartBridge policy, trained only in SuperTuxKart, drives one lap of Mario Circuit in Mario Kart Wii, a game it has never seen. The clip plays at about twice real speed.*

![A driver trained only in SuperTuxKart finishes a Mario Kart Wii lap when it reads the road first](docs/media/teaser.png)

*(a) Six of the 253 SuperTuxKart training tracks. (b) One Mario Kart Wii start on Mario Raceway, never seen in training. KartBridge (top) finishes the lap in 64.0 s. Pixel-based RL (BTR, bottom) leaves the road before the first bend and stops against a wall after 14.6 s.*

## Summary

Pixel-based reinforcement learning can overfit to its training tracks. A Beyond The Rainbow (BTR) agent trained on 253 SuperTuxKart (STK) tracks finishes 37% of the starts on 30 unseen STK tracks. The same algorithm trained on the true road state finishes 99%. Frozen, and following the route of the game's computer-controlled karts, that driver also finishes 71% of the starts in Mario Kart Wii (MKW) without any MKW training. Control transfers between the games; reading the road from pixels is the hard part.

KartBridge therefore separates perception from steering through a shared road state: five centre-line points ahead of the kart and its speed. A small head on frozen DINOv2 features reads the road from the last four frames, a speed estimator reads the speed, and the frozen driver steers from that reading. Trained only in STK, KartBridge finishes 73% of the unseen STK starts and 23% of the MKW starts, against 5% for BTR and 9% for a planner written for MKW.

Road readers that score alike on unseen STK tracks (73–76%) differ widely in MKW (3–28%). Performance in the source simulator alone did not tell which reader would transfer.

![Held-out STK tracks did not separate road readers that differ in Mario Kart Wii](docs/media/transfer.png)

*Starts finished on the unseen STK tracks against starts finished in Mario Kart Wii. Training the reader with 3 of the 6 frame sources and 2 of the 5 augmentations finishes 3 points more STK starts [−2, +9] and 19 points fewer MKW starts [−32, −8].*

## Method

![KartBridge separates visual perception from control through a shared road state](docs/media/method.png)

- **Task, the same for every method.** One decision every 0.1 s: one of five steering levels at full throttle, no brake.
- **Driver.** BTR's implicit quantile network, trained by RL in STK on the true road state (five centre-line points at 5 to 30 m, and the speed), then frozen.
- **Road reader.** A head on frozen DINOv2 ViT-S/14 reads the last four frames and regresses the five points. It is trained on simulator labels from six sources of frames: a rule-based driver's laps, the pipeline's own laps, scattered placements, other karts with action delays, the same with opponents, and the pipeline's laps with opponents. Five augmentations are used: mirror, camera shift and zoom, colour mix, kart, and on-screen display. Four seeds are averaged, each frame also read mirrored.
- **Speed estimator.** A network that reads the kart's speed from the frames.
- **Zero-shot.** Nothing of Mario Kart Wii is used for training or tuning. The game runs in the Dolphin emulator, paused while a policy decides.

## Results

Starts finished (%) with 95% intervals from resampling tracks; progress is the mean share of the lap. STK: 30 unseen tracks, 20 fixed starts each. MKW: all 32 tracks, 160 starts. All learned methods train on the same 253 tracks. The unseen STK tracks were also used to choose methods during development, so they are a development set.

| Kind | Method | STK finished | STK progress | MKW finished | MKW progress |
|---|---|---|---|---|---|
| Reference | Driving straight | 6 [0, 15] | 24 | 0 | 14 |
| Reference | Random steering | 5 [1, 11] | 21 | 0 | 12 |
| A* search | Minimap planner (reads MKW's minimap) | – | – | 9 [3, 18] | 27 |
| Pixel RL | BTR | 37 [24, 51] | 60 | 5 [0, 13] | 16 |
| Pixel RL | BTR + auxiliary loss | 53 [38, 67] | 75 | 7 [1, 15] | 28 |
| Imitation | Action student | 46 [30, 62] | 65 | 1 [0, 3] | 17 |
| Privileged | Oracle driver (true road) | 99 [98, 100] | 100 | 71 [56, 85] | 83 |
| **Ours** | **KartBridge** | **73 [59, 86]** | **86** | **23 [12, 35]** | **49** |

- On the unseen STK tracks KartBridge finishes 36 points more starts than BTR [+21, +51] ([main_method](experiments/main_method/README.md)). In MKW it leads BTR by 18 points [+9, +28] and the minimap planner by 13 [+2, +26].
- On the two final STK test tracks, scored once, it finishes 60% of the starts (24 of 40).
- In three-lap MKW races it finishes 6 of the 32 tracks, one of them after the game's own rescue, at a median of 1.34 times the computer-controlled karts' median time on those six.

<p align="center"><img src="docs/media/same_start.gif" width="640" alt="One Mario Kart Wii start, four policies: only KartBridge finishes"></p>

*One Mario Kart Wii start on Peach Beach, four policies. Top left: an earlier version of KartBridge, trained on 113 more tracks ([experiments/road_reader_variants](experiments/road_reader_variants/README.md)), finishes the lap in 46 s. Top right: pixel BTR trained on 3 tracks. Bottom left: pixel BTR trained on 253 tracks. Bottom right: the minimap planner. A panel fades once its policy fails.*

- Of the 124 MKW starts KartBridge fails, the oracle driver passes the failure point in 118. Its reading 30 m ahead is off by 4.5 m on average on unseen STK tracks and by 6.9 m in MKW.

![Failures in Mario Kart Wii by kind of road](docs/media/failures.png)

*Failures per five laps' length of each kind of road in Mario Kart Wii, with 95% intervals. On single roads, 84% of the distance KartBridge drives, it fails about a quarter as often as BTR. At forks even the oracle driver fails often.*

| Fork: takes the wrong street and turns round | Wide plaza: loses the road | No barrier: falls off the edge |
|---|---|---|
| ![Failure at a fork](docs/media/failure_fork.gif) | ![Failure on a wide plaza](docs/media/failure_wide.gif) | ![Failure at a road edge without a barrier](docs/media/failure_edge.gif) |

*An earlier version of KartBridge failing in Mario Kart Wii.*

Most numbers here are recomputed from the saved results in [experiments/](experiments/README.md), where each study gives what it rests on and what limits it. The per-start results are not kept for the reference rows on STK, BTR and the action student in MKW, the reader with 3 sources and 2 augmentations in MKW, and the failure analysis. The BTR row is BTR's original learner trained under the benchmark's rules on the dataset release v2 ([mask_readers_v2](experiments/mask_readers_v2/README.md)); BTR + auxiliary loss is pixel BTR with a road head on 253 tracks ([baselines](experiments/baselines/README.md)).

## Repository

```
kartbridge/          the package, one subpackage per function
  env/               the SuperTuxKart environment, road geometry, start preparation
  data/              collection, checks, augmentations, reading logs
  models/            road models and their encoders, the segmenter, odometry, the BTR network
  rl/                the BTR learner and training, the offline testbed, distillation, track erasure
  pipeline/          the road reader that feeds the frozen teacher
  eval/              closed-loop evaluation, the 30 unseen tracks, reports, offline scores
  procgen/           the procedural track generator
  contract.py        reads configs/contract/
configs/             one file per method; the benchmark's rules in configs/contract/
experiments/         one folder per study: README, reproduce.sh, saved results; tables.json
checkpoints/         the trained models the studies cite, with a manifest
tools/
  setup/             game data, add-on tracks, kart variants, the dataset, slim checkpoints
  run/               long runs that resume after a crash, the tables, helpers
  mkw/               the Mario Kart Wii driver (Dolphin)
tests/               the benchmark's rules, the scoring, the learners, the tables and the documents
docs/                setup, the benchmark, Mario Kart Wii, and this page's figures
```

| Start here | |
|---|---|
| [docs/setup.md](docs/setup.md) | From a clone to a score: the environment, the game data, a quick check on two tracks, the dataset, training, scoring |
| [docs/benchmark.md](docs/benchmark.md) | The rules every method follows: the task, the track splits, the dataset, the augmentations, the evaluation and its measures |
| [experiments/README.md](experiments/README.md) | Every study, its result and how to reproduce it |
| [docs/mario_kart_wii.md](docs/mario_kart_wii.md) | Zero-shot scoring in Mario Kart Wii |
| [checkpoints/README.md](checkpoints/README.md) | The trained models, with their configs and hashes |

```bash
uv sync --locked && uv run python tools/setup/fetch_assets.py && uv run pytest
```

It needs Linux on x86-64, Python 3.12 and `uv`; PyTorch is pinned to its CUDA 12.8 build. `pyproject.toml` and `uv.lock` pin the environment; the SegFormer segmenters and Depth Anything V2 also need the extra `transformers` (`uv sync --locked --extra transformers`). Collecting frames with masks needs pystk2 rebuilt with a camera patch (`tools/setup/build_pystk2_camera.sh`). DINOv2's weights are not in `checkpoints/`: `torch.hub` downloads them on first use. `experiments/wiirl_btr_road_mask/` is a separate project with its own environment.

## Reproducing the results

Each study's `reproduce.sh` runs its steps; [experiments/README.md](experiments/README.md) says which levels each study offers.

1. **Tables**, minutes, no simulator: every number of the studies' READMEs from the saved results.

   ```bash
   uv run python tools/run/tables.py --check
   ```

2. **Evaluate** a tracked checkpoint in the simulator, two to three hours a method on a T4, for example KartBridge itself on the 30 unseen tracks and the test tracks:

   ```bash
   bash experiments/main_method/reproduce.sh evaluate
   ```

3. **Train** a method from the dataset release, then evaluate it, hours to days a method:

   ```bash
   bash experiments/main_method/reproduce.sh train && bash experiments/main_method/reproduce.sh evaluate
   ```

Rendering is not pixel-reproducible between runs, so a second evaluation differs by a few starts; the scripts print the paired difference from the saved run.

## Data, game files and weights

- SuperTuxKart 1.5 and its add-on tracks are downloaded by `tools/setup/fetch_assets.py` and `tools/setup/fetch_addons.py` ([docs/setup.md](docs/setup.md)).
- The road readers train on a released collection of labelled STK frames, about 14.5 GB. It is not public; it is available from the authors on request ([docs/setup.md](docs/setup.md) section 4).
- Mario Kart Wii needs your own copy of the game. This repository contains no game files, savestates or emulator builds; [docs/mario_kart_wii.md](docs/mario_kart_wii.md) explains the setup. This project is not affiliated with or endorsed by Nintendo. Mario Kart Wii screenshots and clips appear on this page (`docs/media/`) for research illustration only.

## License and acknowledgements

The code of this repository is under the MIT licence ([LICENSE](LICENSE)). The code, models, games and data it uses or downloads keep their own licences: [THIRD_PARTY.md](THIRD_PARTY.md).

KartBridge builds on [BTR](https://github.com/VIPTankz/BTR) and the Mario Kart Wii environment of [Wii-RL](https://github.com/VIPTankz/Wii-RL), [DINOv2](https://github.com/facebookresearch/dinov2), [SuperTuxKart](https://github.com/supertuxkart/stk-code) through PySuperTuxKart2, and [Felk's scripting fork](https://github.com/Felk/dolphin) of the Dolphin emulator.
