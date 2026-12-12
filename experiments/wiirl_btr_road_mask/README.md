# Wii-RL's BTR on SuperTuxKart, and a road-mask BTR tested in Mario Kart Wii

## Question

Does Wii-RL's BTR, the agent that drives Mario Kart Wii from pixels, learn SuperTuxKart tracks, and does what it learns carry to tracks it never saw? And does a BTR that reads a road mask instead of pixels, trained on 1272 generated tracks, drive real STK tracks and Mario Kart Wii?

## Method

This is a separate project. It does not use `kartbridge` or the benchmark: it has its own STK environment, which copies Wii-RL's Mario Kart Wii setup, and imports nothing from the rest of the repository.

- **Environment** (`src/stk_env.py`): one decision every 1/15 s; 140x75 grayscale or depth frames, a stack of 4; 20 actions (5 steering levels, drift, item, throttle always on); +1 per checkpoint (10 per lap), a finish bonus, and -1 with the end of the episode after 11.7 s without progress.
- **Agent**: Wii-RL's `BTR.py`, unmodified (IQN, Munchausen, prioritized replay, noisy nets, IMPALA CNN). With DINOv2 input only the network constructor is swapped (`src/dino_net.py`).
- **Evaluation**: the greedy policy (noise off), solo, 3 laps, 10 races per entry. "Laps" is the mean of laps completed out of 3.
- **Road-mask BTR** (`src/road_mask_v11.py`, `src/road_probe.py`): the input is a 140x75 road mask instead of pixels, so that the policy can be tested in Mario Kart Wii. DINOv2-S patch tokens go through a 64-unit MLP road classifier (`src/road_probe_v11.npz`), trained on exact road masks of 300 generated tracks and the under-kart labels of STK and 8 Mario Kart tracks, then smoothed in time. On 12 held-out generated tracks its overlap with the exact road is 0.85 (0.58 in the upper half of the image). BTR trains on it for 10M steps with 8 environments on all 1272 generated tracks ([generated_tracks](../generated_tracks/README.md)), with mask augmentation and a speed cap drawn per episode in 12 to 18 m/s. The test is held-out tracks only, cap 15 m/s, item button off; success is one lap, with up to 3 resets when stuck; 3 races per track, races 2 and 3 with 3% random actions so that they differ.

## Configs and checkpoints

Each run's settings are its `args.json`, written by `src/train_stk.py`. The run folders, logs and checkpoints are not in this repository. The best checkpoint of each run was:

| File | Run | Steps |
|---|---|---|
| `runs/BTR_STK_lighthouse_gray_k1_s0/model_17M.model` | grayscale, lighthouse | 4.25M |
| `runs/BTR_STK_zengarden_gray_k1_s0/model_12M.model` | grayscale, zengarden | 3.0M |
| `runs/BTR_STK_hacienda_gray_k1_s0/model_12M.model` | grayscale, hacienda | 3.0M |
| `runs/BTR_STK_lighthouse_depth_gt_k1_s0/model_13M.model` | exact depth, lighthouse | 3.25M |
| `runs/BTR_STK_lighthouse_depth_da_k1_s0/model_17M.model` | Depth Anything, lighthouse | 4.25M |
| `runs/BTR_STK_multi4_depth_da_k1_s0/model_24M.model` | B1, 4 tracks | 6.0M |
| `runs/BTR_STK_multi4_depth_da_k1_s0/model_38M.model` | B1, 4 tracks | 9.5M |
| `runs/BTR_STK_multi4_depth_da_dino_k1_s0/model_21M.model` | B2, 4 tracks | 5.25M |

Checkpoints are saved every 250k steps as `model_<N>M.model`, N = steps / 250k (`model_24M` is 6M steps).

## Reproduce

The environment is set up as in [SETUP.md](SETUP.md): a conda environment `kart` with Python 3.12 and pystk2 0.7.4, Wii-RL at commit `d8358cb` in `Wii-RL/` beside `src/`, Depth Anything V2 at `a561b84` in `third_party/Depth-Anything-V2/`, and the Depth Anything V2 Small and DINOv2-S/14 (registers) weights in the Hugging Face and torch hub caches. The shell scripts find `src/` from their own place and write runs to `runs/` beside it; `PY`, `WII_RL`, `DOLPHIN`, `MKW_ISO`, `KART_SITE_PACKAGES`, `FFMPEG`, `MKW_FRAMES` and `TRACKS` override the defaults.

`bash experiments/wiirl_btr_road_mask/reproduce.sh <step>`:

| Step | What it does | Time |
|---|---|---|
| `single <track>` | Single-track BTR on grayscale frames | 3 to 5M steps; not timed here |
| `multi` | 4 training tracks with depth and DINOv2 features (B2) | 6M steps |
| `road_mask` | The road-mask BTR on the 1272 generated tracks | 10M steps |
| `test <model>` | The road-mask BTR's test: 10 STK tracks, then 6 Mario Kart tracks | Hours |

Training needs about 7 GB of RAM (the replay buffer and 8 game processes).

## Results

**Single-track BTR**, grayscale, 10 races each:

| Track | Checkpoint | Finished | Race time | Built-in AI |
|---|---|---|---|---|
| lighthouse | 4.25M steps | 10/10 | 111.4 s | 103.0 s |
| zengarden | 3.0M steps | 10/10 | 92.2 s | 90.7 s |
| hacienda | 3.0M steps | 10/10 | 147.5 s | 140.8 s |

**Cross-track**: mean laps of single-track policies on tracks they never saw. 0 of 10 races finished in every unseen cell.

| Policy (input, trained on) | lighthouse | zengarden | hacienda |
|---|---|---|---|
| grayscale, lighthouse | trained | 0.04 | 0.07 |
| grayscale, zengarden | 0.01 | trained | 0.04 |
| grayscale, hacienda | 0.09 | 0.15 | trained |
| exact depth, lighthouse | trained (112.4 s) | 0.04 | 0.02 |
| Depth Anything depth, lighthouse | trained (116.9 s) | 0.12 | 0.02 |

**Multi-track**: training tracks lighthouse, zengarden, hacienda and scotland; held out snowmountain and olivermath (used neither for training nor for the DINOv2 PCA fit). Best checkpoint of each run, 10 races per track. B1 reads Depth Anything depth, B2 depth and DINOv2 features.

| Track | B1 depth, 6M | B1 depth, 10M | B2 depth + DINO, 6M |
|---|---|---|---|
| lighthouse | 10/10 | 10/10 | 9/10 |
| zengarden | 4/10 | 10/10 | 10/10 |
| hacienda | 0/10 (0.46 laps) | 0/10 (0.75 laps) | 6/10 (2.21 laps) |
| scotland | 9/10 | 10/10 | 10/10 |
| **training tracks overall** | **58%** | **75%** | **88%** |
| snowmountain (held out) | 0/10, 0.48 laps | 0/10, 0.55 laps | 0/10, 0.32 laps |
| olivermath (held out) | 0/10, 0.11 laps | 0/10, 0.22 laps | 0/10, 0.20 laps |

**Perception**:

| Item | Result |
|---|---|
| Depth Anything V2-Small, 266×140 input | 17 ms per batch of 8; Spearman 0.97 vs STK's exact depth |
| DINOv2-S/14 (registers) | 9 ms per batch of 8; 16 PCA dims keep 58% of the variance |
| DINO clusters (k=8, fit on training tracks only) | kart, walls and sky fall into the same clusters on held-out tracks; road splits by material (asphalt vs dirt) |

**Road-mask BTR**, successes:

| Checkpoint | STK generated (5 tracks × 3) | STK real (5 × 3) | Mario Kart (6 × 3) | Total |
|---|---|---|---|---|
| 5M steps | 15/15 | 10/15 | 5/18 | 30/48 |
| 10M steps (`model_40M.model`) | 15/15 | 15/15 | 6/18 | 36/48 |

- BTR learns a single STK track in 3 to 5M steps and finishes 2 to 8% slower than the built-in AI.
- A single-track policy fails within seconds on any other track, with grayscale, exact depth or Depth Anything depth.
- Trained on 4 tracks at once, one policy drives all 4; on the 2 held-out tracks its progress rises from about 0.05 to about 0.3 laps, but it finishes none of 20 races. DINOv2 features help on the training tracks (88% against 75% of races, with 40% fewer steps) and not on the held-out ones.
- The road-mask BTR at 10M steps succeeds in every race on the STK tracks. In Mario Kart Wii it succeeds on Moo Moo Meadows and N64 Mario Raceway, and fails on Luigi Circuit (0.76 to 0.87 laps), Coconut Mall, Mushroom Gorge and DK Summit.

## Limits

- One seed per setup, and 3 to 10 races per track; two held-out tracks in the multi-track study.
- Another task than the benchmark's: 1/15 s decisions, 20 actions, three-lap races, its own success rule. These numbers are not set beside the benchmark's.
- The road-mask BTR's real STK test tracks include lighthouse, zengarden, scotland and hacienda, which are among the benchmark's unseen tracks, and cornfield_crossing, one of its final test tracks.
- The run logs, the per-race results and the checkpoints are not in this repository; the numbers above are as they were reported from them.

## Files

```
src/
  stk_env.py         STK env (matches Wii-RL) + STKVecEnv (one race per process; a comma list of tracks is spread over the envs)
  depth_da.py        Depth Anything V2-Small (+ DINOv2 PCA features), batched in the learner process
  dino_net.py        two-stream BTR network for depth_da_dino (IMPALA CNN on depth, small conv on the DINO grid)
  train_stk.py       BTR training; --obs gray|depth_gt|depth_da|depth_da_dino; --resume continues a run; saves and exits on SIGTERM
  eval_stk.py        greedy eval; --ai for the built-in AI; --video
  record_rollout.py  rollout telemetry for the replay page
  auto_eval.sh       evaluates each new checkpoint during training (per track for multi-track runs)
  final_eval.sh      best checkpoint -> 10 races on every training and held-out track
  cross_eval.sh      cross-track matrix for single-track policies
  multi_chain*.sh    job chains for the multi-track runs (multi_chain2.sh resumes automatically after a crash)
  depth_bench.py     Depth Anything speed and accuracy
  dino_bench.py      DINOv2 speed, PCA fit (dino_pca.npz, training tracks only), cluster check
  survey_tracks.py, ai_reference.json   built-in AI time and length for all 19 race tracks
  viewer/            replay page kart_replay.html + telemetry (the videos are not in the repository)
  road_mask_env.py   road-mask observation (KB_MASK=v9|v10|v11) for STKVecEnv, with mask augmentation
  road_probe.py      the mask: DINO road classifier + post-processing (road_mask_v10.py, road_mask_v11.py and helpers)
  collect_pv3.py, seg_track.py, spm_io.py, build_pv3_tokens.py, fit_probe_v11.py, eval_pv3_gt.py   v11 labels, fit, eval
  mkw/               Mario Kart Wii test in Dolphin (run_mkw.py, race_script.py, launch_ctl.sh)
  tests_v11/         checkpoint tests (1 lap, 3 resets) and the memory watchdog of the v11 run
  ppo_stk.py         PPO trainer (tried before going back to BTR; not used for the results above)
SETUP.md             environment setup (conda, pystk2, Dolphin build, gotchas)
```

`src/viewer/` holds the telemetry of the cross-track replays and `kart_replay.html`, which plays them; its `record.log` files are the original logs.

References: BTR, Clark et al., ICML 2025 (arXiv 2411.03820); [Wii-RL](https://github.com/VIPTankz/Wii-RL); Depth Anything V2, Yang et al., NeurIPS 2024; DINOv2 with registers, Darcet et al., ICLR 2024; CoinRun, Cobbe et al., ICML 2019; Procgen, Cobbe et al., ICML 2020.
