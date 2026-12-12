# Mario Kart Wii, zero-shot

## Question

Do methods trained only in SuperTuxKart drive Mario Kart Wii, a game they never saw? Nothing of Mario Kart Wii is used for training or tuning; no method is chosen on it.

## Method

The game runs in Felk's scripting fork of the Dolphin emulator, paused while a policy decides ([docs/mario_kart_wii.md](../../docs/mario_kart_wii.md)). The task is STK's as far as it carries over: one decision per 0.1 s, five steering levels at full throttle, no brake. Frames are Dolphin's output with the HUD, shrunk to the policy's size. The pipelines use the teacher and the odometry trained with the camera shift.

| Method | What drives | Kind of result |
|---|---|---|
| `contract` | The [main method](../main_method/README.md) | Zero-shot |
| `final`, `varied` | The final four and the varied four of [road_reader_variants](../road_reader_variants/README.md) | Zero-shot, references |
| `btr253`, `btr3` | Pixel BTR on 253 tracks, and the original BTR on 3 tracks ([baselines](../baselines/README.md)) | Zero-shot, references |
| `minimap_graph` | A planner written for this game: it finds our icon on the minimap by template matching, thins the minimap's track to a one-way graph and routes on it with A* (`tools/mkw/minimap.py`) | A baseline written for the game |
| `straight`, `random` | Driving straight, random steering | Floors |
| `oracle` | The teacher on the CPU karts' mean route, read from memory (`tools/mkw/route.py`) | Privileged, a diagnostic upper bound for control |

**The comparison protocol**: one lap from the grid, 5 starts on each of the 32 tracks, so 160 starts. Intervals redraw the 32 tracks. The game's first two cups of each series are the easier 16, the other two the harder 16. **The race**: one three-lap solo time trial per track under the game's rules, where the game puts a fallen kart back on the road (a rescue). Its time is set against the median time of the CPU karts in VS races on the same track.

## Configs and checkpoints

The methods' checkpoints are listed in [checkpoints/README.md](../../checkpoints/README.md); `tools/mkw/chain.sh` names them per method (`MKW_MODELS`). The contract's road models are not in this repository.

## Reproduce

`bash experiments/mario_kart_wii/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the table below from the saved starts and races | Nothing beyond `uv sync` | A minute |
| `drive` | Every method of the table with the tracked checkpoints, then the races and the CPU karts' route | A copy of the game, Dolphin and `MKW_ROOT` ([docs/mario_kart_wii.md](../../docs/mario_kart_wii.md) section 3) | Hours a method; not timed as a whole |

## Results

The comparison protocol, one run each, from 2026-11-23 to 11-30. Differences are against the final four on the same draws.

<!-- table mkw: final contract varied btr253 btr3 minimap_graph straight random oracle -->
| Method | Finish a lap, of 160 | Mean progress (%) | Easier 16, of 80 | Harder 16, of 80 | Minus `final`: finish | Minus `final`: progress (points) | Races finished, of 32 | Time over the CPU karts' median |
|---|---|---|---|---|---|---|---|---|
| `final` | 45 [25, 67] | 50 [38, 62] | 34 [18, 50] | 11 [2, 23] |  |  | 6 | 1.28 (on 6) |
| `contract` | 36 [19, 56] | 49 [38, 60] | 26 [12, 42] | 10 [2, 21] | -9 [-25, +5] | -1 [-7, +4] | 6 (1 after a rescue) | 1.34 (on 6) |
| `varied` | 48 [28, 69] | 51 [39, 63] | 33 [17, 50] | 15 [5, 27] | +3 [-14, +18] | +1 [-5, +7] | not run |  |
| `btr253` | 11 [2, 24] | 28 [20, 36] | 10 [1, 22] | 1 [0, 3] | -34 [-53, -17] | -22 [-31, -14] | not run |  |
| `btr3` | 0 [0, 0] | 6 [4, 10] | 0 [0, 0] | 0 [0, 0] | -45 [-67, -25] | -44 [-55, -32] | not run |  |
| `minimap_graph` | 15 [4, 29] | 27 [18, 37] | 13 [3, 26] | 2 [0, 6] | -30 [-53, -9] | -23 [-34, -12] | 0 |  |
| `straight` | 0 [0, 0] | 14 [10, 18] | 0 [0, 0] | 0 [0, 0] | -45 [-67, -25] | -36 [-47, -25] | not run |  |
| `random` | 0 [0, 0] | 12 [9, 15] | 0 [0, 0] | 0 [0, 0] | -45 [-67, -25] | -38 [-49, -28] | not run |  |
| `oracle` | 113 [89, 136] | 83 [72, 92] | 66 [52, 78] | 47 [27, 65] | +68 [+40, +96] | +32 [+20, +45] | not run |  |
<!-- /table -->

- The main method finishes 21 more starts than the minimap planner [3, 41] and 25 more than pixel BTR on 253 tracks [11, 41] (table in [main_method](../main_method/README.md)).
- Road readers that score alike on the 30 unseen STK tracks differ more in Mario Kart Wii. The varied four have mean progress 0.022 laps lower than the main method in STK [-0.044, -0.004], and 3 points higher here [-4, +9].
- The oracle shows that the frozen teacher steers well in this game when it is given the road: reading the road is what fails.
- A second run of the final four on 2026-11-28 finished 48 of 160 starts and 7 races; its reports are not in this repository.

## Limits

- One run of each method; the races are one per track.
- Every run used Dolphin on Windows. Scores from the native Linux build ([docs/mario_kart_wii.md](../../docs/mario_kart_wii.md) section 8) are not mixed with them.
- The failure analysis by kind of road, and the calibration to the game, are not in this repository.

## Files

| Path | What it holds |
|---|---|
| `results/comparison/<method>/tracks.json`, `tracks_more.json` | The comparison protocol's starts: the first 16 tracks and the other 16, or all 32 in one file |
| `results/race/race_rescue_<method>.json` | The three-lap races under the game's rules |
| `results/race/vs_final.json`, `vs_cpu_times.json` | VS races that time the CPU karts |
| `reproduce.sh` | The commands above |
