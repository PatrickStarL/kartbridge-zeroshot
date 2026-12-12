# Experiments

One folder per study. Each has a `README.md` with the same sections (Question, Method, Configs and checkpoints, Reproduce, Results, Limits, Files), a `reproduce.sh`, and its saved results. The code they share is the package `kartbridge/`, with one config per method in `configs/`; the folders hold no code of their own, except the separate project `wiirl_btr_road_mask/`.

Every table in these READMEs is rendered from [tables.json](tables.json), which `tools/run/tables.py` recomputes from the saved per-track and per-start results with the benchmark's report ([docs/benchmark.md](../docs/benchmark.md) section 4.2). `uv run pytest` fails when a table and the results disagree.

## Three levels of reproduction

| Level | What it reproduces | Needs | Time |
|---|---|---|---|
| 1. Tables | Every number of a README, from the saved results | `uv sync` only | Minutes: `uv run python tools/run/tables.py --check` |
| 2. Evaluate | The closed loop of a tracked checkpoint, on the 30 unseen tracks or in Mario Kart Wii | The game data ([docs/setup.md](../docs/setup.md) section 2); for Mario Kart Wii a copy of the game | Two to three hours a method on a T4 |
| 3. Train | A method from the dataset, then its evaluation | The dataset release, on request ([docs/setup.md](../docs/setup.md) section 4) | Hours to days a method |

A second evaluation of the same method differs by a few starts, because rendering is not pixel-reproducible between runs ([docs/benchmark.md](../docs/benchmark.md) section 4.1). Compare a new run with the saved one through the report's paired interval, not start by start.

## The studies

STK numbers are completed starts of 600 on the 30 unseen tracks (20 starts a track, main score), with 95% intervals over tracks. Mario Kart Wii numbers are starts that finish a lap, of 160. The 30 unseen tracks were used to choose methods, so they are a development set.

| Folder | Question | Result | In the benchmark | Levels |
|---|---|---|---|---|
| [main_method](main_method/README.md) | The main method: four frozen-DINOv2 road models on all six kinds of frames, a frozen teacher | STK 438 [351, 517]; test tracks 24 of 40; Mario Kart Wii 36 [19, 56], 6 of 32 races | Yes | 1, 3 (its road models are not tracked) |
| [road_reader_variants](road_reader_variants/README.md) | Other road models under the same teacher: from scratch, DINOv2 on three kinds, 113 extra tracks, 280x150 frames | 427 to 456 starts; no difference from the baseline that the intervals resolve | Two in, two references | 1, 2, 3 |
| [ablations](ablations/README.md) | The main method with one layer changed | Three kinds instead of six: -10 [-46, +21]; the other ablations not run | Yes | 1, 3 |
| [baselines](baselines/README.md) | The teacher on the true road, pixel BTR, the student | Teacher 596; pixel BTR 315; student 275 | Upper bound in, the rest references | 1, 2, 3 |
| [mario_kart_wii](mario_kart_wii/README.md) | The main method, its variants and baselines zero-shot in Mario Kart Wii, with the minimap planner and the oracle | From 0 (floors) to 48 starts; oracle 113 | Yes | 1, 2 |
| [mask_readers_v2](mask_readers_v2/README.md) | Segmentation masks as the road model's input, and the original BTR learner, on release v2 | Masks beside RGB +31 [-27, +93] against RGB alone; original BTR 221 | Yes, release v2 | 1, 3 |
| [depth_anything](depth_anything/README.md) | Estimated depth as the road model's input, alone or beside DINOv2 | Depth alone 263, -177 against the main method's two seeds; beside DINOv2 440 | Yes | 1, 3 |
| [generated_tracks](generated_tracks/README.md) | A procedural track generator, and road models and pixel BTR trained with its tracks | Real and generated tracks +8 [-12, +26] against real alone | References | 1, generator |
| [track_erasure](track_erasure/README.md) | Keeping pixel BTR's encoder from naming the training track, on the offline testbed | Every arm agrees with the rule less than its control, by 0.9 to 8.0 points | Yes, offline | 1, 3 |
| [masks_and_depth_stk15](masks_and_depth_stk15/README.md) | An earlier study of masks and depth as the reader's input | Depth beside masks +60 [13, 113] against masks alone; no reader differs from DINOv2 | No, an earlier evaluation | 1 |
| [wiirl_btr_road_mask](wiirl_btr_road_mask/README.md) | Wii-RL's BTR on STK, across tracks, and a road-mask BTR tested in Mario Kart Wii | Single-track policies fail on other tracks; the road-mask BTR succeeds in 6 of 18 Mario Kart races | No, a separate project | 3 |

## Files

| Path | What it holds |
|---|---|
| `<study>/` | One study: `README.md`, `reproduce.sh`, `results/` |
| `tables.json` | Every table of the READMEs, recomputed by `tools/run/tables.py` |
