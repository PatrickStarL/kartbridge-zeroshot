# stk_btr: Wii-RL's BTR on SuperTuxKart (single-track, cross-track and multi-track experiments)

This folder does not use the framework (`kartbridge`): it has its own STK environment and imports nothing from the rest of the repository.

- **Environment**: copies Wii-RL's Mario Kart Wii setup. One decision every 1/15 s (4/60 s); 140×75 grayscale or depth,
  4-frame stack; 20 actions (5 steering levels × drift × item, throttle always on); +1 per checkpoint (10 per lap),
  finish bonus, −1 and episode end after 11.7 s without progress.
- **Agent**: Wii-RL's `BTR.py`, unmodified (IQN + Munchausen + PER + noisy nets + IMPALA CNN). With DINO input only the
  network constructor is swapped.
- **Evaluation**: greedy policy (noise off), solo, 3 laps, 10 races per entry. "Laps" = mean laps completed out of 3.

## Conclusions

1. BTR learns a single STK track in 3–5M steps, finishing 2–8% slower than the built-in AI.
2. A single-track policy memorises its track and fails within seconds on any other track. Switching the input to exact
   depth or Depth Anything depth does not change this.
3. Trained on 4 tracks at once, one policy drives all 4. On 2 held-out tracks its progress rises a little (from about
   0.05 to about 0.3 laps), but it finishes none of 20 races.
4. Adding DINOv2 features makes learning on the training tracks clearly better (88% vs 75% of races finished, with 40%
   fewer steps), but does not help on the held-out tracks.
5. This matches OpenAI's CoinRun / Procgen results (Cobbe et al. 2019, 2020): pixel-based RL policies memorise their
   training levels, and the generalization gap closes only with hundreds to thousands of training levels. STK has 19
   race tracks, so adding tracks alone cannot reach that regime.

Caveats: one seed per setup; two held-out tracks.

## Results

### 1. Single-track BTR (grayscale)

| Track | Checkpoint | Finished | Race time | Built-in AI |
|---|---|---|---|---|
| lighthouse | 4.25M steps | 10/10 | 111.4 s | 103.0 s |
| zengarden | 3.0M steps | 10/10 | 92.2 s | 90.7 s |
| hacienda | 3.0M steps | 10/10 | 147.5 s | 140.8 s |

### 2. Cross-track (mean laps of single-track policies on tracks they never saw)

| Policy (input, trained on) | lighthouse | zengarden | hacienda |
|---|---|---|---|
| grayscale, lighthouse | trained | 0.04 | 0.07 |
| grayscale, zengarden | 0.01 | trained | 0.04 |
| grayscale, hacienda | 0.09 | 0.15 | trained |
| exact depth, lighthouse | trained (112.4 s) | 0.04 | 0.02 |
| Depth Anything depth, lighthouse | trained (116.9 s) | 0.12 | 0.02 |

0/10 races finished in every unseen cell.

### 3. Multi-track: 4 training tracks, 2 held out

Training tracks: lighthouse, zengarden, hacienda, scotland. Held out: snowmountain, olivermath (used neither for
training nor for the DINO PCA fit). Best checkpoint of each run, 10 races per track.

| Track | B1 depth, 6M | B1 depth, 10M | B2 depth + DINO, 6M |
|---|---|---|---|
| lighthouse | 10/10 | 10/10 | 9/10 |
| zengarden | 4/10 | 10/10 | 10/10 |
| hacienda | 0/10 (0.46 laps) | 0/10 (0.75 laps) | 6/10 (2.21 laps) |
| scotland | 9/10 | 10/10 | 10/10 |
| **training tracks overall** | **58%** | **75%** | **88%** |
| snowmountain (held out) | 0/10, 0.48 laps | 0/10, 0.55 laps | 0/10, 0.32 laps |
| olivermath (held out) | 0/10, 0.11 laps | 0/10, 0.22 laps | 0/10, 0.20 laps |

At 5.0M steps B2 finished 75% of training-track races, B1 33% (`runs/BTR_STK_multi4_*/evals.log`).

### 4. Perception benchmarks

| Item | Result |
|---|---|
| Depth Anything V2-Small, 266×140 input | 17 ms per batch of 8; Spearman 0.97 vs STK's exact depth |
| DINOv2-S/14 (registers) | 9 ms per batch of 8; 16 PCA dims keep 58% of the variance |
| DINO clusters (k=8, fit on training tracks only) | kart, walls and sky fall into the same clusters on held-out tracks; road splits by material (asphalt vs dirt) |

### 5. Road-mask BTR: mask v11, 1272 generated tracks, speed cap (`runs/BTR_STK_v11_cap15_s0`)

The input is a 140×75 road mask (v11) instead of pixels, so the policy can be tested on Mario Kart Wii.

- **Mask v11** (`road_mask_v11.py`, `road_probe.py`): DINOv2-S patch tokens → a 64-unit MLP road classifier
  (`road_probe_v11.npz`), trained on exact road masks of 300 generated tracks (`collect_pv3.py` replays each drive with
  the road painted one colour; `seg_track.py`, `build_pv3_tokens.py`, `fit_probe_v11.py --model mlp --negw 2`) plus the
  under-kart labels of STK and 8 Mario Kart tracks. Then the v10 post-processing (colour model, edge regions, temporal
  averaging, hysteresis), with no fixed sky cut. On 12 held-out generated tracks the overlap with the exact road goes
  from 0.73 (v10) to 0.85, and from 0.32 to 0.58 in the upper half of the image.
- **Training**: BTR as above, 10M steps, 8 envs, all 1272 generated tracks (272 proc + 1000 pv3), mask augmentation,
  gas released above a speed cap drawn per episode in 12–18 m/s (`--speed_cap 15 --speed_cap_range 12,18`), item
  button off from 2.46M steps (`--no_fire 1`), replay buffer 2^17. The run was resumed several times
  (`tests_v11/keep_alive.sh` stops and resumes it cleanly before the trainer's memory runs out).
- **Test**: held-out tracks only, cap 15 m/s (Mario Kart: the same share of top speed), item button off. Success = one
  lap; up to 3 resets when stuck (STK: the game's rescue; Mario Kart: back up for 1.5 s). 3 races per track; races 2 and
  3 use 3% random actions so they differ (`tests_v11/test_ckpt.sh`, `tests_v11/final_tests.sh`).

| Checkpoint | STK generated (5 tracks × 3) | STK real (5 × 3) | Mario Kart (6 × 3) | Total |
|---|---|---|---|---|
| 5M steps | 15/15 | 10/15 | 5/18 | 30/48 |
| 10M steps (`model_40M.model`) | 15/15 | 15/15 | 6/18 | 36/48 |

10M succeeds on every STK track in every race. On Mario Kart it succeeds on Moo Moo Meadows and N64 Mario Raceway and
fails on Luigi Circuit (0.76–0.87 laps), Coconut Mall, Mushroom Gorge and DK Summit. Per-race results:
`runs/BTR_STK_v11_cap15_s0/test_5M_10M_x3.csv`; one-race results of the 2M–10M checkpoints: `races.csv`.

## Layout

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
  viewer/            replay page kart_replay.html + telemetry (videos are not in the repo; see the hosted page)
  road_mask_env.py   road-mask observation (KB_MASK=v9|v10|v11) for STKVecEnv, with mask augmentation
  road_probe.py      the mask: DINO road classifier + post-processing (road_mask_v10.py, road_mask_v11.py and helpers)
  collect_pv3.py, seg_track.py, spm_io.py, build_pv3_tokens.py, fit_probe_v11.py, eval_pv3_gt.py   v11 labels, fit, eval
  mkw/               Mario Kart Wii test in Dolphin (run_mkw.py, race_script.py, launch_ctl.sh)
  tests_v11/         checkpoint tests (1 lap, 3 resets) and the memory watchdog of the v11 run
  ppo_stk.py         PPO trainer (tried before going back to BTR; not used for the results above)
runs/                logs, results and the best checkpoint of every run
  BTR_STK_<run>/     args.json, episodes.csv, evals.log (multi-track runs also evals_tracks.log), curves.png
  cross_track/       cross-track and final 6-track evaluation logs
SETUP.md             environment setup (conda, pystk2, Dolphin build, gotchas)
```

Checkpoints are saved every 250k steps as `model_<N>M.model`, N = steps / 250k (`model_24M` = 6M steps).

## Checkpoints

The best checkpoint of each run is stored next to its `args.json`, so `eval_stk.py` picks up the right settings:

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

## Dependencies and running

External code goes inside `experiments/stk_btr/` (the code looks for it one level above `src/`):

| Folder | Repo | Commit |
|---|---|---|
| `Wii-RL/` | https://github.com/VIPTankz/Wii-RL | `d8358cb` (unmodified) |
| `third_party/Depth-Anything-V2/` | https://github.com/DepthAnything/Depth-Anything-V2 | `a561b84` |

Weights to download separately: Depth-Anything-V2-Small (`depth_anything_v2_vits.pth`, Hugging Face) and DINOv2-S/14
with registers (`dinov2_vits14_reg4_pretrain.pth`, torch hub). Their paths are set at the top of `depth_da.py`.

> **Change the paths before running the shell scripts.** `K`, `R` and `PY` at the top of every `src/*.sh` are absolute
> paths from the original machine, written here as `/path/to/...`. Set them to your `experiments/stk_btr/src`, `experiments/stk_btr/runs` and Python.
> The same goes for the weight paths in `depth_da.py` and the `--out` examples in the `*_bench.py` docstrings.

```bash
conda activate kart
export GALLIUM_DRIVER=d3d12   # GPU rendering under WSL2
cd experiments/stk_btr/src
python train_stk.py --track lighthouse,zengarden,hacienda,scotland --obs depth_da_dino --steps 6000000 \
    --name BTR_STK_multi4_depth_da_dino_k1_s0
python train_stk.py --resume ../runs/BTR_STK_multi4_depth_da_dino_k1_s0 --steps 6000000
LIBGL_ALWAYS_SOFTWARE=1 python eval_stk.py --model ../runs/BTR_STK_multi4_depth_da_dino_k1_s0/model_21M.model \
    --track snowmountain --episodes 10 --device cpu
```

Known issues: during long runs under WSL2 the GPU driver sometimes fails with `CUDA error: unknown error`;
`multi_chain2.sh` resumes from the latest checkpoint automatically. Training needs about 7 GB RAM (replay buffer +
8 game processes).

## References

- BTR: Clark et al., ICML 2025. https://arxiv.org/abs/2411.03820 · Wii-RL: https://github.com/VIPTankz/Wii-RL
- Depth Anything V2: Yang et al., NeurIPS 2024 · DINOv2 with registers: Darcet et al., ICLR 2024
- CoinRun: Cobbe et al., ICML 2019 · Procgen: Cobbe et al., ICML 2020
