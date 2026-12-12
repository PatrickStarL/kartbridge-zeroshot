# Mario Kart Wii: scoring STK-trained methods in another game

This guide sets up Mario Kart Wii from a clone and scores methods trained in STK on it, zero-shot: nothing of the game is used before the test. It is written for someone who has the repository and the game image and nothing else. The numbers are in [experiments/mario_kart_wii](../experiments/mario_kart_wii/README.md). Section 6 separates what we checked from what we chose, so that a wrong choice can be found and changed.

Calibrating to the game, adapting to it and the failure analysis are not in this repository. The oracle on the CPU karts' route is here, as a diagnostic (section 5).

## 1. What runs where

```
WSL (this repository)                              Windows host
tools/mkw/drive.py  ── TCP 127.0.0.1:26400+n ──▶  Dolphin.exe (Felk's fork, dolphin<n>/)
  road models, odometry, teacher                     tools/mkw/dolphin_script.py runs inside it:
  one decision per 0.1 s of game time                loads savestates, holds the stick, reads memory
  ◀── frame (834x456 RGB) + race state ──────────    Mario Kart Wii (RMCP01)
```

The emulator waits while the driver decides, so a slow model costs time and not decisions. The policy reads frames only. The race state from memory (progress, position, speed, every kart's progress) is privileged, as STK's is: it scores the starts and times the CPU karts, and nothing else.

| File | What it does |
|---|---|
| `tools/mkw/drive.py` | Drives a set of savestates with a controller and writes one report: `pipeline`, `policy` (BTR on pixels), `minimap_graph` (section 5), `straight`, `random`, or `oracle` (privileged, a diagnostic) |
| `tools/mkw/route.py` | The CPU karts' mean path per track from traced VS races: the oracle's road |
| `tools/mkw/dolphin_script.py` | The side inside Dolphin. Python standard library only; `drive.py` copies it into the Dolphin folder |
| `tools/mkw/states.py` | Walks the menus and saves one savestate per track at its countdown: time trials, and VS races against the CPU karts |
| `tools/mkw/minimap.py` | The minimap planner, a controller written for this game (section 5) |
| `tools/mkw/report.py` | Reads the reports: `summary`, every method's scores with intervals as experiments/mario_kart_wii/ reports them; a table per track; two reports compared; a race's measures |
| `tools/mkw/chain.sh` | Every score as a named stage that skips what is done |

## 2. What you need

- Windows 10 or 11 with WSL2, and this repository in WSL with `uv sync --locked` done. This is the setup the scores come from. Plain Linux works with a native build of the fork (end of section 3); Wii-RL's Windows build under Wine did not.
- The game image of the European version, **RMCP01**, MD5 `e7b1ff1fabb0789482ce2cb0661d986e`. It is not in the repository and must not be put there (`.gitignore` blocks `*.iso`). The memory addresses are for this version only.
- About 10 GB on a Windows drive: 4.4 GB for the image, 2.5 GB for the savestates, about 1 MB per filmed start.
- A GPU helps but is not needed. Each driver process takes about 1.6 GB of RAM.

The tracked checkpoints are enough: the teacher (`checkpoints/btr_geometry_teacher_seed831_600k.pt`), the odometry trained with the camera shift (`checkpoints/odometry_pose253_shift_seed831.pt`), and the road models listed in [checkpoints/README.md](../checkpoints/README.md). The DINOv2 road models store no DINOv2 weights; `torch.hub` downloads them on first use.

## 3. Setup

Pick a folder on a Windows drive and call it `MKW_ROOT` (from WSL it is `/mnt/<drive>/...`).

```bash
export MKW_ROOT=/mnt/d/kartbridge_mkw && mkdir -p $MKW_ROOT/game && cd $MKW_ROOT
curl -LO https://github.com/VIPTankz/Wii-RL/releases/download/dolphin/dolphin0.zip && unzip dolphin0.zip
curl -LO https://github.com/VIPTankz/Wii-RL/releases/download/savestates/MarioKartSaveStates.zip && unzip MarioKartSaveStates.zip
sed -i 's/^Enabled = True/Enabled = False/' dolphin0/User/Config/Dolphin.ini   # the build ships with usage analytics on
cp <the game image> game/mkw.iso && md5sum game/mkw.iso                        # must print e7b1ff1f...
cp -r dolphin0 dolphin1                                                        # a second copy, to run two at once
```

Then, from the repository:

```bash
MKW_ROOT=/mnt/d/kartbridge_mkw bash tools/mkw/chain.sh smoke        # five minutes
```

A Dolphin window opens on the Windows desktop and closes by itself. `smoke` drives Luigi Circuit once straight ahead and once with the pipeline. Expect the straight drive to stall within the first fifth of the lap and the pipeline to finish the lap in about 40 s of game time (39.4 s on 2026-11-28); `runs/eval/mkw/smoke_final.json` says `"completed": true`, and the film is in `$MKW_ROOT/films/`. If Dolphin does not connect, read `$MKW_ROOT/dolphin0/kartbridge_dolphin_error.txt`.

Make the savestates once, about a minute a track (a second Dolphin can make them while the first drives):

```bash
uv run python tools/mkw/states.py --mkw-root $MKW_ROOT --instance 1 --port 26401                  # TimeTrialStates/
uv run python tools/mkw/states.py --mkw-root $MKW_ROOT --instance 1 --port 26401 --mode vs        # VSStates/
```

Each track prints `saved` or why it was not, and leaves a picture of its start beside the savestate. **Look at the 32 pictures**: the script checks the course id, the number of karts and the item setting in memory, and a picture is the only check that the menus went where they should.

**Plain Linux.** When `wslpath` is missing, `drive.py` starts a native build of Felk's fork instead; its build and savestates are in section 8. Its scores are not mixed with the Windows ones.

## 4. The stages

Every stage is a function of `tools/mkw/chain.sh`. A stage skips reports that exist, so a stopped chain is started again with the same command.

```bash
MKW_ROOT=/mnt/d/kartbridge_mkw bash tools/mkw/chain.sh zero_shot references baselines minimap_graph races
MKW_MODELS=contract MKW_ROOT=... bash tools/mkw/chain.sh zero_shot races     # another set of road models
```

| Stage | What it runs | Reports in `runs/eval/mkw/` | Game time |
|---|---|---|---|
| `smoke` | Luigi Circuit, one start, straight then the pipeline | `smoke_*.json` | 5 min |
| `zero_shot` | The comparison protocol (section 5) on the 32 time trials, the pipeline with `$MKW_MODELS` | `tracks_<models>.json`, `tracks_more_<models>.json` | 1 h |
| `references` | The same with straight driving and random steering: floors, not baselines | `tracks_straight`, `tracks_random` (and `_more_`) | 1 h |
| `baselines` | The same with BTR on pixels trained in STK only, on 3 and on 253 tracks | `tracks_btr3`, `tracks_btr253` (and `_more_`) | 1.5 h |
| `minimap_graph` | The same and one race per track with the minimap planner | `tracks_minimap_graph`, `race_rescue_minimap_graph` | 4 h |
| `luigi` | Wii-RL's eight starts of Luigi Circuit among eleven CPU karts | `luigi_<models>.json` | 25 min |
| `races` | The main score: one three-lap time trial per track under the game's rules (`race_rescue_`), the same with STK's strict rule (`race_`), and one VS race per track, run on until every CPU kart finishes (`vs_`) | `race_*.json`, `vs_*.json` | 2.5 h |
| `cpu_times` | VS races again where not every CPU kart finished while ours was followed | `vs_cpu_times.json` | 20 min |
| `policy` | `zero_shot` for any BTR on pixels: `MKW_CHECKPOINT=<policy.pt> MKW_NAME=<name>` | `tracks_<name>.json` (and `_more_`) | 45 min |
| `routes`, `oracle` | The route from the traces `vs` writes, then the teacher on it with the speed in memory (game unit 0.0025 m, section 6.2): a diagnostic | `$MKW_ROOT/routes/`, `oracle.json` | 1.5 h |
| `summary` | `report.py summary` on every method that has reports, against `$MKW_MODELS` | `summary.json`, `summary.txt` | seconds |

`MKW_MODELS` picks the road models: `final` (the default, the final four), `varied` (the varied four), `dinov2` (DINOv2 on three kinds), `baseline`, or `contract` (the contract's main method, from `runs/road_models/contract/` once trained). The pipeline always uses the teacher and the odometry trained with the camera shift.

Lanes run side by side, one per copy of Dolphin (`cp -r dolphin0 dolphin<n>`, `MKW_INSTANCE=<n>`); four ran together on an 8-core machine with 6 GB of GPU. A job a lane has started is claimed in `runs/eval/mkw/.claims/` and skipped by the others; a lane started again frees the claims it left. A run that fails is tried once more, and `drive.py` resumes it from the starts it had finished (`<report>.partial.jsonl`), so a crash costs one start.

Reading the reports:

```bash
uv run python tools/mkw/report.py summary --runs final oracle btr253 btr3 minimap_graph straight random --base final \
    --output runs/eval/mkw/summary.json                                  # the scores experiments/mario_kart_wii/ quotes
uv run python tools/mkw/report.py table                                   # one row per track, every report
uv run python tools/mkw/report.py race --report runs/eval/mkw/race_rescue_final.json --vs runs/eval/mkw/vs_*.json --tracks
uv run python tools/mkw/report.py compare --other runs/eval/mkw/tracks{,_more}_btr253.json --base runs/eval/mkw/tracks{,_more}_final.json
```

`summary` finds a method's two halves (`tracks_<name>.json`, `tracks_more_<name>.json`) and its race (`race_rescue_<name>.json`) by name, or takes `name=path[,path]`. Per method it gives the starts that finish a lap and the mean progress on the 32 tracks, the easier 16 and the harder 16, each with its 95% interval; how the other starts ended; the race's four measures; and each method minus the base, with how many times as many starts the base finishes. It refuses a method that lacks a track. `compare` scores only the tracks both sides have: give both halves of each.

A single run outside the chain:

```bash
uv run python tools/mkw/drive.py --mkw-root $MKW_ROOT --states TimeTrialStates --savestates mushroom_gorge.sav \
    --controller pipeline --mirror --odometry checkpoints/odometry_pose253_shift_seed831.pt \
    --road-model checkpoints/road_final_280x150_seed83{1,2,3,4}.pt --film-dir $MKW_ROOT/films --output runs/eval/mkw/try_gorge.json
```

## 5. The task, the score and what counts as zero-shot

The task is STK's ([benchmark.md](benchmark.md) section 1) as far as it carries over.

| | STK | Mario Kart Wii |
|---|---|---|
| Decision | 0.1 s | 6 game frames at 60 a second, counted on the race's own frame counter |
| Action | Five steering levels, full throttle | The stick's X at -1, -0.4, 0, 0.4, 1, the A button held. No drift, brake, item or trick button is ever pressed |
| Kart | tux | Mario, Standard Kart M, manual drift (the kart drifts only on a button), 150cc |

**The main score** is the game's own race: one three-lap solo time trial per track, 32 tracks, from the grid, under the game's rules. After a fall the game puts the kart back and it drives on. A race is given up after 15 s without new progress (a kart turned round, stuck, or falling at one place again and again) or at the horizon; giving up ends the wait and is not a score. Four measures come from that one race, each for its own question:

| Question | Measure | Unit |
|---|---|---|
| Does it finish? | Tracks finished | of 32 |
| How far does it get when it does not? | Share of the race covered | 0 to 100%, mean over the 32 tracks |
| How much did the game help? | Rescues | per race; finished tracks split into those without a rescue and those with |
| How fast is it? | Time over the CPU karts' median time on that track | a ratio, on finished tracks only |

One race per track is one trial, so read the 32 tracks together, not one track.

**Groups and selection.** Every score is reported on all 32 tracks and on the game's easier and harder 16 (`evaluation.json`, `mkw.groups`): the first two cups of each series are the easier, and they are: the final four's mean progress is 64% there and 36% on the harder 16. No method is chosen on this game, and the 32 tracks are not split into halves to choose on. Difficulty belongs to the track: two runs of one method rank the tracks alike (Spearman 0.98), and 16 tracks gave no completed start to any of five pipeline runs, so a half of 16 tracks cannot tell methods apart unless they differ a lot.

**The comparison protocol** is STK's, carried over: one lap from the grid, five starts per track that differ in their first decisions, a start ended by 5 s without progress. `report.py compare` gives the starts that finish a lap and the mean progress, with 95% intervals from redrawing the 32 tracks (the contract's interval). It is there to set a Mario Kart Wii number beside the STK table, and it has three weaknesses here: the five starts share one grid and are close to one trial; a fall ends a start only because the rescue takes longer than 5 s; and one lap cannot be timed against the CPU karts' three.

**Zero-shot** means that nothing of Mario Kart Wii was used before the test: no frames, labels or measured numbers in training or tuning. Every controller here is zero-shot. A controller written for this game by hand is not transfer and is listed apart as a baseline: the minimap planner reads only the frame, finds our icon on the minimap by OpenCV template matching, thins the pixels that looked like track in enough frames to a centreline (scikit-image), makes it a networkx graph, takes out the nodes just driven over so a route only goes forward, finds the path to a node 90 pixels along the track with A*, and steers at a point on it. Until that map has settled, or when no route is found, it steers at the track on rings around the icon. It stores no map and trains no detector: the minimap already shows the whole track and is always on screen. Calibrated and adapted results are not produced here. The oracle is a diagnostic: the teacher on the CPU karts' route with the speed in memory, an upper bound for control with this interface, reported beside the others and never as a result ([experiments/mario_kart_wii](../experiments/mario_kart_wii/README.md)).

## 6. What is checked and what is chosen

### 6.1 Checked

Each line was tested as said, between 2026-11-20 and 2026-11-30. Rerun the test if you change the game version, the Dolphin build or the script.

| Fact | How it was checked |
|---|---|
| A decision is 6 game frames, sometimes 7, and 60 game frames are one second of the race | Six of Dolphin's frame events advanced the on-screen timer by five frames, so the driver counts the race's frame counter instead. On film, a start of 268 decisions ends with the game's timer at 26.82 s |
| Our kart's race completion is 1.0 at the start line and grows by 1 per lap | A start scored as one lap of progress from the grid is one lap round the track on film (Luigi Circuit) |
| The race stage is below 2 during the countdown, 2 while racing, 4 when over | The driver waits for 2 in every start, and on film the first frame after the handover shows the game's "GO!" |
| Writing a course id at RaceConfig + 0x1758 in the menu makes the race load that track | Found by choosing three tracks and comparing memory. For all 16 locked tracks the course id read back in the race is the one wanted, and the 16 pictures show the right tracks |
| Item mode 3 is "no items", and the menus do not set it reliably | With the Rules screen left to presses, the setting came out as 2 or 1 and our kart held an item. It is now written into memory with the course id, and every VS savestate is saved only if it reads 3 |
| A VS race ends when the last CPU kart finishes, whatever our kart is doing | One Luigi race stepped to its end: the last CPU kart finished at step 993 and the race ended in that step with our kart at 3.73 of 4.0. So our three-lap time comes from the time trial |
| The driver ends only its own Dolphin | `taskkill` on the process id the script reports; two copies ran side by side through this |
| The small road-model checkpoints read as the full ones | `tools/setup/slim_checkpoint.py` compares the two on random frames before it writes, bit for bit |
| The odometry in `checkpoints/` is the one the reported runs used | Its weights equal those of the run the reports name |

### 6.2 Chosen or assumed

Each line is a choice of ours that could have been made otherwise, or something we believe and did not test. If the results look wrong, look here first.

| # | Choice or assumption | Why | What else is possible | Change it |
|---|---|---|---|---|
| 1 | No drift, at full throttle, five stick positions | The task of STK | Mario Kart Wii is built around drifting: without it the kart's tightest turn is wide. Automatic drift (a menu choice, no extra button) would tighten hard turns | `states.py`, the fourth press of `to_course_select` chooses manual |
| 2 | Mario in the Standard Kart M | The first choice of the menu; medium weight | Karts and bikes differ in turning, speed and off-road loss, and in what the camera shows | `states.py`, the character and vehicle presses |
| 3 | The main score lets the game rescue the kart, and gives a race up after 15 s without progress | A fall costs time in this game and does not end the race; 15 s is three times a rescue | STK's strict rule, 5 s, under which a fall ends the start (`race_*`, and the one-lap reports) | `drive.py --stall-seconds` |
| 4 | One race per track is the unit, three laps | The game's race; cheaper than five one-lap starts, which share one grid | Several races per track with different first decisions; one lap | stage `races` |
| 5 | The five starts of a track are the grid with five perturbations | A time trial has one start. The emulator repeats itself, so five starts are close to one trial | Savestates along the lap, as Wii-RL's eight on Luigi Circuit | `states.py` saves at the countdown only |
| 6 | The accelerator is released during the countdown | So the kart does not burn out, and the handover is the start of the race | Hold it at the right moment for the start boost | `drive.py`, `run_start` |
| 7 | The frame is Dolphin's 834x456 output with the HUD, shrunk with the area filter, not cropped | The varied and final road models were trained for a HUD and a bigger kart | Crop or shift the frame so that the horizon sits where STK's does; hide the HUD with a game code | `drive.py`, `shrink` |
| 8 | The teacher's speed is read by the odometry trained with the camera shift | The road models and the odometry read metres through STK's camera; with the shift both keep one scale when the camera moves | A constant speed (`--speed`, no `--odometry`) | `chain.sh`, `odometry` |
| 9 | Our three-lap time is from a solo time trial and the CPU karts' from a VS race | The game ends a VS race when the CPU karts finish | The two races differ: alone against eleven karts on the road. Both are 150cc without items | stage `races` |
| 10 | CPU karts on Hard, 150cc | The save's defaults | Easy or Normal CPU karts | `states.py --mode vs`, the Rules screen |
| 11 | The CPU karts' lap times are read from their race completion | The same field as ours, per kart | Not compared with the game's results screen | `drive.py`, `note_laps` |
| 12 | Wii-RL's eight Luigi savestates are used as they come | They are the only starts along a lap | We did not check their item setting or the CPU difficulty; treat `luigi_*` as a second look, not a main score | |
| 13 | How a failed start ended is read from its last 10 s (`report.py`, `END_KINDS`): fell, stuck, wrong way, adrift | Set on 43 failed starts and checked on one film per track, 13 tracks | Read the films in `$MKW_ROOT/films` | `report.py end_kind` |
| 14 | The minimap planner's settings: a pixel is track if it looked so in 30% of the frames, 40 nodes of trail taken out, a route 90 pixels long, the aim 3 icon radii out, the map used after 30 decisions; the ring fallback at 3.4, 4.6 and 6 icon radii | Set by eye on frames of six tracks and one try on each | Other settings; another planner | `minimap.py` constants |

### 6.3 Things that went wrong once

- Steps times 0.1 s is not time: a decision is sometimes 7 frames. Use `seconds`.
- A VS race made through the menus had items on. Every race result from before the item setting was written into memory was thrown away.
- `pkill Dolphin` ends the other lane's emulator too. Only `Dolphin.close()` ends one.
- The link between WSL and every Dolphin once reset at once and WSL restarted; reports written only at the end were lost. Reports now resume (section 4).
- The Dolphin window takes the keyboard focus when it opens. Do not type a password while a chain starts a run.
- Films and logs go on the Windows drive (`$MKW_ROOT`), not into the WSL disk, which does not shrink again.
- A queue script that is still running must not be edited: bash reads it as it goes. Stop it, change it, start it again; finished reports are skipped.

## 7. Changing things

- **Another controller.** `drive.py` calls `act(observation, state, frame)` once per decision; `observation` is the last four frames at the road models' size, `state` the race state from memory, which a test-time policy must not read, and `frame` the full frame. Add a branch in `main` and a name to `--controller`.
- **Another set of road models.** Add a name to `models()` in `chain.sh`.
- **Another kart, character or drift mode.** Change the presses in `states.py`, make a new folder of savestates, and pass it with `--states`. The reports name the folder.
- **Another version of the game.** The addresses in `dolphin_script.py` are Wii-RL's for RMCP01. Other regions need their own, and none of the checks of 6.1 carries over.
- **Adding to this guide.** A new fact goes into 6.1 only with its test. Anything picked without one goes into 6.2 with what else was possible.

## 8. Plain Linux

The rest of the setup is section 3. Build Felk's fork natively; its scripting links the system Python. Checked on Ubuntu 24.04 (Qt 6.4, Python 3.12, fork commit `a22afcb`): `smoke` passes, the pipeline finishing Luigi Circuit in 36.1 s of game time. Scores from this build are not mixed with the Windows ones in one table, since the two render differently.

```bash
# Build dependencies: Dolphin's list for Ubuntu plus python3-dev (Qt 6 base, private and svg, the usual codec and input libraries).
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/Felk/dolphin.git $MKW_ROOT/felk-dolphin
cmake -S $MKW_ROOT/felk-dolphin -B $MKW_ROOT/felk-dolphin/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLINUX_LOCAL_DEV=true \
    -DPython3_EXECUTABLE=/usr/bin/python3 -DENABLE_ANALYTICS=OFF -DUSE_DISCORD_PRESENCE=OFF   # outside any conda environment
ninja -C $MKW_ROOT/felk-dolphin/build && ln -s ../../Data/Sys $MKW_ROOT/felk-dolphin/build/Binaries/Sys
mkdir $MKW_ROOT/dolphin0 && cp -a <Wii-RL's dolphin0>/User $MKW_ROOT/dolphin0/User      # its settings, as on Windows
sed -i 's/^GFXBackend = .*/GFXBackend = OGL/' $MKW_ROOT/dolphin0/User/Config/Dolphin.ini
ln -s ../felk-dolphin/build/Binaries/dolphin-emu $MKW_ROOT/dolphin0/dolphin-emu
Xvfb :97 -screen 0 1280x1024x24 &  export DISPLAY=:97                                   # or the desktop
uv run python tools/mkw/states.py --mkw-root $MKW_ROOT --no-menu-state                   # about 75 s a track
```

`drive.py` starts `dolphin0/dolphin-emu --user dolphin0/User` when `wslpath` is missing. This build does not write a savestate asked for in the menus (one at a race's countdown is written at once), so `--no-menu-state` walks the menus from the start for every track in a new Dolphin. Wii-RL's eight Luigi Circuit savestates come from the Windows build and were not tried here.
