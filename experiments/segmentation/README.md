# Segmentation masks and Depth Anything depth as the road reader's input (STK 1.5)

What the road model should read, inside the pipeline of road models + teacher: RGB, the segmenter's road masks,
frozen DINOv2 features, Depth Anything depth, and combinations of them. Scored the way the pipeline is scored, on the
30 unseen tracks, 20 starts a track, with the teacher of 600k decisions and the odometry.

This folder holds the STK 1.5 part of a branch of the team's archive (`ding`, tag `archive/2026-11-30-ding-1981268`).
The studies on the old game (PySuperTuxKart 1.1.2, ground-truth masks as an upper bound, pure pursuit as the driver)
stay on that branch; its report is `results/seg_gt_ceiling/summary.md` there.

**It does not run against this repository's `stk_algo`.** The experiments were run on the exploration branch at
`a40fdff`, before the framework existed; the framework moved every module these scripts import and
collects its data through `stk_algo.data`. See "Porting" below.

## Results

Two-seed ensembles, 30 unseen tracks × 20 starts, starts completed out of 600, the exploration branch's evaluation (leaving the road
does not end a start):

| road reader | starts | tracks ≥ 18/20 | offline aim error (m) |
|---|---|---|---|
| RGB | 343 | 13 | 2.15 |
| predicted masks | 368 | 16 | 1.82 |
| DINOv2 + depth | 412 | 18 | 1.91 |
| DINOv2 | 415 | 18 | 1.90 |
| DINOv2 + masks (fusion) | 416 | 18 | 1.77 |
| **depth + masks** | **428** | **19** | **1.76** |
| record 4.29's recipe, 4 seeds | 434 | 19 | — |
| the teacher on the true road | 596 | 30 | — |

- **Masks alone lose where no road edge is in view.** On metal-island-2 the road is wider than the frame, the lower
  half is all road, and a mask carries no direction: 3 of 20 starts against DINOv2's 19. Offline that track is a NaN
  for every reader, so the offline mean misses the mask's worst case.
- **Depth closes that hole.** Depth + masks completes 18 of 20 on metal-island-2 and 14 on abyss (0 with masks), and
  stalls on the fewest starts (90 against DINOv2's 112). It beats the masks in 99.5% of 5000 redraws of the 30 tracks,
  the one clear gain in these runs.
- **Against DINOv2 it is a tie.** 428 against 415, more in 72.8% of redraws, below the exploration branch's 90% rule; 7 tracks better,
  8 worse. The two fail on different tracks: depth + masks wins usc70 (20 against 7), jungle_1 (13 against 3) and
  snowtuxpeak (7 against 3); DINOv2 wins grand-coastia (7 against 0, where the segmenter is weakest), abyss and
  night-by-the-sea.
- **Depth beside DINOv2 adds nothing** (412 against 415), as masks beside DINOv2 did not (416).
- Decision written in `results/stk15/summary.md`: the road reader stays DINOv2 in STK; depth + masks is the candidate
  to test in Mario Kart Wii, where depth was the proposal's bridge between the games. Every closed loop was run once;
  the single-seed numbers (420 for depth + masks against 401 for DINOv2) read the same way.

## Layout

| Path | Contents |
|---|---|
| `scripts/stk15_pipeline.py` | Segmenter checks and training, road models of every input (rgb, dino, pseg_mix, seg, fusion, dapseg_mix, fusion_da), Depth Anything on stored frames, and the closed loop with masks and depth computed per new frame |
| `scripts/seg_segmenter.py` | SegFormer-B0 (Cityscapes weights, 4-class head, appearance augmentation); `stk15_pipeline.py` imports its model and training pieces |
| `scripts/seg_collect_stk15.py` | Collects frames and geometric labels on STK 1.5, through the pystk2 camera patch |
| `scripts/seg_geom_labels.py`, `scripts/seg_label_check.py` | The geometric label functions and the label checks the collector uses |
| `scripts/seg_spotcheck_stk15.py`, `scripts/cloud_camera_check.py` | The label spot-check sheet and the camera-matrix check |
| `cloud/` | The AWS queues: instance setup, collection, segmenter and road models, closed loops, the depth run, the depth-only run |
| `results/stk15/` | `summary.md` (the report), every closed-loop report per track, road-model reports, depth correlations, `metal_island_2_masks.png` |
| `results/spotcheck_stk15/`, `results/cloud_camera_check/` | The label pictures |

## Running it

The branch `ding` and its tag are in the team's archive, which is not public. With access to the archive:

```bash
git clone https://github.com/PatrickStarL/kartBridge && cd kartBridge
git checkout archive/2026-11-30-ding-1981268     # or: git checkout origin/ding
```

That commit has these files where the scripts expect them (`scripts/`, `cloud/`). The commands are in
`results/stk15/summary.md` (one section per study) and the queues in `cloud/`; `cloud/setup_instance.sh` sets the
instance up and `cloud/push.sh` copies the branch's checkout to it.

## Porting

The modules moved; the names did not:

| in this folder | in the framework |
|---|---|
| `stk_algo.road_model` | `stk_algo.models.road_model` |
| `stk_algo.odometry` | `stk_algo.models.odometry` |
| `stk_algo.geometry` | `stk_algo.env.geometry` |
| `stk_algo.source` | `stk_algo.env.source` |
| `stk_algo.road_data` | `stk_algo.data.logs` |
| `stk_algo.learner` | `stk_algo.rl.learner` |
| `stk_algo.modular` (`RoadReader`) | `stk_algo.pipeline.reader` |
| `stk_algo.evaluate` | `stk_algo.eval.evaluate` |
| `color_mix` | `stk_algo.data.augment` |

Beyond the imports a port needs the data layer (the framework collects `runs/data/contract/<kind>/<track>.npz` and
checks it with `stk_algo.data.check`; these scripts read `runs/data/seg_frames_{train,unseen}.npz`, which carry the
geometric masks and the road points with the frames) and a closed loop under `stk_algo.eval.unseen` instead of this
snapshot's own `probe`. A ported reader is retrained and rescored under the contract before its numbers are quoted
beside the framework's.
