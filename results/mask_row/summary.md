# Road readers with segmentation masks, on release v2

Closed-loop results, paired comparisons and the offline screen of five road readers on the 30 unseen tracks. Twenty starts a track, 600 in all; the main rule and the 2 s rule ran once each. The readers: 1 `mask`, a network trained from scratch on RGB and segmentation masks; 2 `scratch`, the same on RGB alone; 3 `original`, the original BTR learner, which steers from the frames without a road reading; 4 `seg_only`, masks alone; 5 `dinov2`, RGB through frozen DINOv2. All train on release v2, the six kinds of frames collected again with masks.

This folder is built by `make_results.py` from a local copy of the instance's results (`runs/eval/`, `runs/studies/`; `kb_manifest.sha256` in the copy holds the SHA-256 of every source file). A number here changes only through those files.

## Closed-loop totals

| Experiment | Main rule: completed | Main rule: mean progress | 2 s rule: completed | 2 s rule: mean progress |
|---|---|---|---|---|
| 1 mask | 412/600 [324, 495] | 0.810 [0.709, 0.902] | 336/600 [236, 430] | 0.732 [0.616, 0.840] |
| 2 scratch | 381/600 [297, 462] | 0.798 [0.699, 0.889] | 265/600 [175, 357] | 0.666 [0.556, 0.773] |
| 3 original | 221/600 [141, 306] | 0.598 [0.481, 0.714] | 134/600 [67, 206] | 0.461 [0.344, 0.582] |
| 4 seg_only | 384/600 [285, 477] | 0.788 [0.680, 0.890] | 320/600 [219, 415] | 0.724 [0.607, 0.833] |
| 5 dinov2 | 446/600 [360, 524] | 0.853 [0.754, 0.936] | 366/600 [269, 457] | 0.774 [0.664, 0.874] |

## Paired comparisons

Bold where the interval excludes 0. The first four rows take experiment 2 as the base (`--base scratch`), the last row experiment 1 (`--base mask`).

| Comparison | Main rule: completed | Main rule: mean progress | 2 s rule: completed | 2 s rule: mean progress |
|---|---|---|---|---|
| 1 − 2 | +31 [-27, +93] | +0.013 [-0.058, +0.094] | +71 [-5, +147] | +0.066 [-0.024, +0.159] |
| 3 − 2 | **-160 [-236, -84]** | **-0.200 [-0.300, -0.105]** | **-131 [-203, -65]** | **-0.205 [-0.309, -0.106]** |
| 4 − 2 | +3 [-66, +75] | -0.010 [-0.095, +0.079] | +55 [-21, +129] | +0.058 [-0.032, +0.152] |
| 5 − 2 | +65 [-11, +139] | +0.055 [-0.035, +0.144] | **+101 [+16, +185]** | **+0.107 [+0.004, +0.206]** |
| 4 − 1 | **-28 [-60, -1]** | -0.022 [-0.058, +0.006] | -16 [-42, +6] | -0.008 [-0.035, +0.018] |

## How each start ended

**Main rule**

| Experiment | completed | stalled | teleport | offroad | time_limit |
|---|---|---|---|---|---|
| 1 mask | 412 | 113 | 56 | 0 | 19 |
| 2 scratch | 381 | 135 | 64 | 0 | 20 |
| 3 original | 221 | 255 | 104 | 0 | 20 |
| 4 seg_only | 384 | 128 | 68 | 0 | 20 |
| 5 dinov2 | 446 | 75 | 60 | 0 | 19 |

**2 s rule**

| Experiment | completed | stalled | teleport | offroad | time_limit |
|---|---|---|---|---|---|
| 1 mask | 336 | 7 | 23 | 215 | 19 |
| 2 scratch | 265 | 16 | 27 | 272 | 20 |
| 3 original | 134 | 13 | 40 | 393 | 20 |
| 4 seg_only | 320 | 7 | 26 | 227 | 20 |
| 5 dinov2 | 366 | 3 | 29 | 184 | 18 |

## Offline regret (mean of two seeds)

Lower is better. Driving straight has a regret of 0.347 to 0.670. Experiment 3 steers directly and gives no road reading, so it has no regret. The numbers per seed are in `offline_regret.csv`.

| Experiment | rule frames, built-in unseen | rule frames, add-on unseen | rule frames, training, validation part | own frames, built-in unseen | own frames, add-on unseen | own frames, training, validation part |
|---|---|---|---|---|---|---|
| 1 mask | 0.078 | 0.133 | 0.132 | 0.143 | 0.158 | 0.176 |
| 2 scratch | 0.101 | 0.137 | 0.151 | 0.134 | 0.219 | 0.212 |
| 4 seg_only | 0.088 | 0.133 | 0.128 | 0.156 | 0.167 | 0.172 |
| 5 dinov2 | 0.087 | 0.117 | 0.126 | 0.132 | 0.201 | 0.153 |

## Completed starts per track (out of 20)

| Track | Main rule 1 | Main rule 2 | Main rule 3 | Main rule 4 | Main rule 5 | 2 s rule 1 | 2 s rule 2 | 2 s rule 3 | 2 s rule 4 | 2 s rule 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| abyss | 20 | 16 | 1 | 13 | 13 | 20 | 9 | 0 | 14 | 5 |
| around-the-abandoned-house_1 | 6 | 13 | 1 | 1 | 20 | 0 | 0 | 0 | 0 | 2 |
| baseball-field | 9 | 20 | 8 | 5 | 0 | 0 | 20 | 7 | 0 | 0 |
| battery-jumpscare | 20 | 20 | 18 | 20 | 20 | 20 | 20 | 18 | 20 | 20 |
| bebelious-circuit-1 | 20 | 20 | 15 | 20 | 20 | 20 | 20 | 14 | 20 | 20 |
| charmey | 20 | 20 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 |
| cyberpark-x-3 | 5 | 0 | 0 | 3 | 4 | 5 | 0 | 0 | 6 | 2 |
| dangerous-mini-plateau | 0 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dani-s-race-karting | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| grand-coastia--not-complete-- | 3 | 2 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 2 |
| hacienda | 16 | 11 | 0 | 20 | 19 | 15 | 9 | 0 | 19 | 19 |
| inuksuk--alpine- | 17 | 18 | 11 | 20 | 20 | 2 | 0 | 5 | 0 | 20 |
| jungle-cave | 20 | 20 | 20 | 20 | 20 | 18 | 15 | 20 | 20 | 20 |
| jungle_1 | 3 | 3 | 0 | 1 | 19 | 2 | 1 | 0 | 2 | 19 |
| lacer-trac | 19 | 9 | 0 | 18 | 20 | 19 | 9 | 0 | 17 | 20 |
| lighthouse | 20 | 19 | 12 | 20 | 20 | 20 | 4 | 1 | 20 | 20 |
| metal-island-2 | 11 | 8 | 3 | 0 | 20 | 10 | 7 | 6 | 1 | 20 |
| monandgo | 20 | 20 | 3 | 20 | 16 | 19 | 4 | 0 | 16 | 8 |
| motorsport-land | 20 | 20 | 19 | 20 | 20 | 20 | 20 | 19 | 20 | 20 |
| night-by-the-sea | 0 | 8 | 1 | 0 | 6 | 0 | 7 | 0 | 0 | 6 |
| roving-city | 20 | 20 | 19 | 20 | 20 | 20 | 20 | 13 | 20 | 20 |
| rt2-sunset-speedway | 20 | 20 | 17 | 20 | 20 | 20 | 20 | 10 | 20 | 20 |
| salzfelden | 19 | 6 | 19 | 20 | 19 | 3 | 0 | 0 | 5 | 4 |
| scotland | 20 | 20 | 12 | 20 | 20 | 20 | 20 | 12 | 20 | 20 |
| snowtuxpeak | 0 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| stadium-v | 3 | 6 | 12 | 3 | 5 | 2 | 2 | 6 | 0 | 0 |
| supertux-raceway | 20 | 20 | 0 | 20 | 20 | 20 | 20 | 0 | 20 | 20 |
| usc70 | 20 | 0 | 0 | 20 | 20 | 20 | 0 | 0 | 20 | 20 |
| what-a-mesh | 20 | 18 | 7 | 20 | 20 | 20 | 18 | 1 | 20 | 20 |
| zengarden | 20 | 20 | 2 | 20 | 20 | 20 | 20 | 2 | 20 | 19 |

Mean progress and end reasons are in `per_track.csv`.

## Notes

- Experiment 3 has one model, seed 831, without mirror averaging; its last stage trained on 251 tracks (sand-road-way and chemisay were removed after they crashed). Experiments 1, 2, 4 and 5 average the models of seeds 831 and 832, with mirror averaging.
- These 30 tracks were used to choose methods during the exploration, so they are a development set.
- The 20 starts of a track are highly correlated. The intervals resample tracks (the number of draws, the confidence level and the seed are in `configs/contract/evaluation.json`), so they are wider than intervals over starts.
- Experiment 5 cannot be compared directly with the 440/600 that the same recipe reached on release v1 frames (CONTRACT.md 4.1).
- Experiment 4's main-rule closed loop shared one GPU with experiment 5's training. That lengthened the wall-clock time; the closed loop steps in lockstep, so the decisions are unaffected.

## Files

- `per_track.csv`: one row per rule, experiment and track, with the starts, the completed starts, the mean highest progress and the count of each end reason.
- `offline_regret.csv`: experiments 1, 2, 4 and 5, rule and own frames, three groups of tracks; regret and agreement per seed and for the mean of two seeds, and the regret of driving straight and of the teacher at 14 m/s.
- `paired_report/`: the raw output of `kartbridge.eval.report`. `five_*.txt` take scratch as the base, `mask_vs_seg_only_*.txt` mask.
- `make_results.py`: builds this folder. Usage: `python results/mask_row/make_results.py <backup folder>`; the backup folder holds `runs/eval/` and `runs/studies/`, laid out as `runs/` on the instance.
