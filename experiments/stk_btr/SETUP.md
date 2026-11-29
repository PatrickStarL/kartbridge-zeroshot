# Environment setup (WSL2 Ubuntu 24.04, RTX 4060 Ti 8 GB, no sudo)

Verified 2026-10-12.

## Layout

```
project/
  BTR/        VIPTankz/BTR – original BTR (Atari), for reference/sanity checks
  Wii-RL/     VIPTankz/Wii-RL – BTR + Mario Kart Wii (Dolphin) env
    dolphin0/                     Felk's scripting Dolphin fork, built locally (see below)
    MarioKartSaveStates/          downloaded via scripts/download_savestates.py
    BTR_MarioKart2000M_82M.model  pretrained model (GitHub release "model")
    game/mkw.iso                  <-- NOT included; you must supply your own (RMCP01, md5 e7b1ff1f...)
~/src/stk/SuperTuxKart-1.5-linux-x86_64/   official STK 1.5 game, for playing by hand
~/src/dolphin-felk/                       Dolphin source + build dir
```

## Conda envs

| env | python | used for |
|---|---|---|
| `kart` | 3.12 | Wii-RL, pystk2, Dolphin (its embedded Python is this env's libpython) |
| `btr-atari` | 3.11 | `BTR/` Atari code (needs gymnasium 0.29.1 + ale-py 0.8.1 + shimmy 0.2.1; gymnasium 1.x changes vector autoreset) |

`kart`: torch 2.11+cu128, gymnasium 1.1.1, pysupertuxkart2 0.7.4, plus conda-forge build deps for Dolphin
(cmake, ninja, qt6-main, gxx 13, zlib, xcb-util-cursor, libusb, libevdev, alsa, pulse).

## Display / GPU environment variables (needed in VS Code terminals)

```bash
export DISPLAY=:0 WAYLAND_DISPLAY=wayland-0
export GALLIUM_DRIVER=d3d12   # otherwise Mesa falls back to llvmpipe (CPU rendering)
```

## Smoke tests

```bash
# BTR on Atari (~145 env-steps/s with 8 envs, learning starts at 4k steps in --testing mode)
cd project/BTR && conda run --no-capture-output -n btr-atari python main.py --game Pong --testing 1

# SuperTuxKart: play by hand
~/src/stk/SuperTuxKart-1.5-linux-x86_64/run_game.sh

# Mario Kart Wii (needs game/mkw.iso)
cd project/Wii-RL && conda activate kart && python BTR_test.py --model_path BTR_MarioKart2000M_82M.model
```

## Gotchas found

- **RAM**: WSL sees ~7.7 GB. Wii-RL's default replay buffer (2^20 × 75×140 uint8 frames) needs **12.8 GB**,
  and `BTR_test.py` allocates it too. Pass a smaller `max_mem_size` to `Agent(...)` (e.g. 2^17 ≈ 1.6 GB),
  or raise the WSL memory limit in `C:\Users\<you>\.wslconfig`.
- The pretrained model was trained with `layer_norm=False` (the default in `BTR_test.py`).
- **pystk2 speed**: the ~60 steps/s cap comes from `GraphicsConfig.display=True` (the default draws a window every
  step). `kartbridge/stk_env.py` sets `display=False`: ~170–180 steps/s per process even with CPU (llvmpipe) rendering.
- Each pystk2 worker uses ~620 MB RAM (measured with llvmpipe).
- **pystk2 depth** is the raw GL z-buffer (HUD regions = 0 when overlay is on), not metric distance.
  `1 - depth` is proportional to inverse depth, which is what `stk_env.depth_obs` uses (per-frame normalized, like
  Depth Anything's relative inverse depth). Far geometry ends up very dark; normalization is an ablation to run.
- pystk2 segfaults on `pystk2.clean()` at exit (harmless; use `os._exit(0)`).
- `Wii-RL/kill_dolphins.py` looks for `Dolphin.exe`; on Linux the process is `dolphin-emu`.

## Building Felk's Dolphin without sudo (conda deps)

`scripts/build-dolphin-linux.sh` assumes system packages, so it was done manually with two local CMake patches:

1. `Externals/zlib-ng/CMakeLists.txt` → use conda zlib (`find_package(ZLIB REQUIRED GLOBAL)`); the bundled
   hidden-visibility zlib-ng fails to link against conda's Qt6.
2. `Source/Core/DolphinQt/CMakeLists.txt` → add `find_package(Qt6 COMPONENTS GuiPrivate)` and link
   `Qt6::GuiPrivate` (conda Qt keeps `qpa/` private headers separate).

```bash
cd ~/src/dolphin-felk/Build
conda run -n kart bash -c 'cmake .. -G Ninja -DLINUX_LOCAL_DEV=true -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DUSE_SYSTEM_FMT=OFF -DCMAKE_BUILD_TYPE=Release -DPython3_ROOT_DIR=$CONDA_PREFIX -DPython3_FIND_STRATEGY=LOCATION \
  -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DENABLE_TESTS=OFF -DENABLE_ANALYTICS=OFF -DUSE_DISCORD_PRESENCE=OFF \
  -DZLIB_INCLUDE_DIR=$CONDA_PREFIX/include -DZLIB_LIBRARY=$CONDA_PREFIX/lib/libz.so && ninja -j6'
cp -r ../Data/Sys Binaries/ && touch Binaries/portable.txt && cp -r Binaries <Wii-RL>/dolphin0
```

Use `-j6`, not `-j$(nproc)`: 12 jobs can run out of WSL memory.

## kartbridge/ (our code)

| file | what |
|---|---|
| `stk_env.py` | STK env mirroring Wii-RL (1/15 s decisions, gray 140×75 ×4, 20 actions, checkpoint reward) + `STKVecEnv` with DolphinEnv's interface |
| `check_stk_env.py` | sanity checks: AI driver gets exactly 29 checkpoints + finish bonus; random policy hits the stuck timeout; vec env |
| `train_stk.py` | Wii-RL's BTR `Agent` (unmodified) on STK; `--dump_batch` checks replay stacks; logs `runs/<name>/episodes.csv` |
| `eval_stk.py` | greedy eval (noise off), `--ai` for the built-in AI reference, `--video` |

Reference: built-in STK AI, lighthouse, 3 laps solo: ~103 s.
For CPU-only tests set `LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=`.
