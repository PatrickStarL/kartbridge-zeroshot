# Setup and commands

From a clone to a scored method: the environment, the game data, a quick check on two tracks, the benchmark's dataset, training each method, and scoring it. The rules are in [benchmark.md](benchmark.md); each method, with the commands that reproduce its results, is in [experiments/](../experiments/README.md). Run every command from the repository root.

## 1. Environment

x86_64 Linux or WSL2, [uv](https://docs.astral.sh/uv/), 16 GB of RAM. Training needs an NVIDIA GPU; evaluation also runs on the CPU with `--device cpu` where a command has it, slowly. We used an RTX 3060 Laptop with 6 GB and an AWS `g4dn.xlarge` (4 vCPUs, 16 GB, one T4). The simulator renders through EGL on the NVIDIA driver and needs no display. On WSL with an integrated GPU beside the NVIDIA one, set `export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` in every shell: otherwise the simulator may render on the integrated GPU, much slower and with slightly different frames. Each start of it prints lines such as `MESA: error: ZINK: failed to choose pdev`, `libEGL warning: egl: failed to create dri2 screen` and `queue ... destroyed while proxies still attached`; they are harmless.

```bash
uv sync --locked                          # Python 3.12, PyTorch 2.7.1 + CUDA 12.8, PySuperTuxKart2 0.7.4
uv run python tools/setup/fetch_assets.py # STK 1.5 into assets/, about 780 MB, checksum-verified
uv run pytest                             # the contract, the scoring rules and the learners; under a minute, no simulator
```

`transformers` is an optional extra of the lock, version 4.46.3: the SegFormer segmenters ([mask_readers_v2](../experiments/mask_readers_v2/README.md)) and Depth Anything V2 ([depth_anything](../experiments/depth_anything/README.md)) need it. `uv sync --locked --extra transformers` installs it; their `reproduce.sh` does so on its own. A later `uv sync` without `--extra` removes it again, while `uv run` keeps it.

GitHub Actions runs the same tests and `tools/run/tables.py --check` on every push to `main`, with the CPU build of PyTorch (`.github/workflows/tests.yml`).

If the STK 1.5 assets are elsewhere on the machine, a link named `assets` that points at the folder holding `stk-1.5/` works too. Never write into it.

## 2. Game data

```bash
uv run python tools/setup/fetch_addons.py      # the 273 add-on tracks of train and unseen_addon, about 3 GB
uv run python tools/setup/physics_variants.py  # runs/data/physics/: the add-on tracks and 72 karts (stock and variants), as links
```

`fetch_addons.py` downloads each track's pinned archive and stops if an unpacked folder's hash differs from `configs/contract/splits.json`. `--tracks` fetches a few; `--reference-only` adds the 113 tracks that only the reference recipes use. `physics_variants.py` is seeded and writes the same variants on every machine; the dataset is collected and pixel BTR trained in `runs/data/physics/stk-1.5`, and the evaluation reads `runs/data/addons/stk-1.5`.

## 3. A quick check on two tracks

About half an hour on a 6 GB laptop GPU, two thirds of it the two closed loops at the end. It runs every entry point once: the collections, training and offline scores on lighthouse and usc70, the closed loop on lighthouse and on the three tracks of `btr_original`. None of it is a result. It collects without masks, because the official pystk2 wheel exposes no camera; after the build of section 4 it runs with masks as `uv run --no-sync` without `--without-masks`. The kind `own_traffic` downloads DINOv2 through `torch.hub` on first use, into the torch cache (`~/.cache/torch`, or `$TORCH_HOME`).

```bash
uv run python tools/setup/fetch_addons.py --tracks usc70
uv run python tools/setup/physics_variants.py
Q=runs/data/quick
T=checkpoints/btr_geometry_teacher_seed831_600k.pt
O=checkpoints/odometry_pose253_seed831.pt
B="checkpoints/road_rgb253_combined_seed831.pt checkpoints/road_rgb253_combined_seed832.pt checkpoints/road_rgb253_combined_seed833.pt checkpoints/road_rgb253_combined_seed834.pt"

# Collect each kind of frames, and check them against the contract
uv run python -m kartbridge.data.collect --kind rule --tracks lighthouse usc70 --root $Q --without-masks
for kind in own scatter karts traffic own_traffic; do
  uv run python -m kartbridge.data.collect --kind $kind --tracks lighthouse --root $Q --without-masks
done
uv run python -m kartbridge.data.check --kind rule --tracks lighthouse usc70 --root $Q --without-masks --output runs/quick/check_rule.json
uv run python -m kartbridge.data.check --kind own_traffic --tracks lighthouse --root $Q --without-masks --output runs/quick/check_own_traffic.json

# Train, one epoch: road models (a recipe on its own kinds), the odometry
# --tracks replaces the recipe's training split, --heldout-tracks the tracks it is scored on after training
uv run python -m kartbridge.models.road_model --recipe configs/road_rule_only.yaml --root $Q --tracks lighthouse \
    --heldout-tracks usc70 --epochs 1 --output runs/quick/road_rule_only.pt
uv run python -m kartbridge.models.road_model --recipe configs/road_contract.yaml --root $Q --tracks lighthouse \
    --heldout-tracks usc70 --epochs 1 --output runs/quick/road_contract.pt
uv run python -m kartbridge.models.odometry --root $Q --tracks lighthouse --test-tracks usc70 --epochs 1 --output runs/quick/odometry.pt

# Score offline: the regret under the teacher's Q, another game's stand-ins
uv run python -m kartbridge.eval.offline_regret --data $Q/rule --tracks lighthouse usc70 \
    --road-models runs/quick/road_rule_only.pt $B --ensemble --output runs/quick/offline_regret.json
uv run python -m kartbridge.eval.standins --data $Q/rule --tracks usc70 --road-models runs/quick/road_contract.pt --mirror \
    --odometry $O --edits unchanged "mkw: 8 rows up, vehicle, hud" --output runs/quick/standins.json

# The learners, a few thousand decisions: pixel BTR under the contract, the teacher, the student, the offline testbed
uv run python -m kartbridge.rl.train --config configs/btr_rgb_contract.yaml --tracks lighthouse usc70 --steps 6000 --output runs/quick/rl
uv run python -m kartbridge.rl.train --config configs/btr_geometry_teacher.yaml --tracks lighthouse --steps 6000 --output runs/quick/teacher
uv run python -m kartbridge.rl.distill --config configs/distill_student.yaml --teacher $T --tracks lighthouse --steps 6000 \
    --output runs/quick/student
uv run python -m kartbridge.rl.offline --config configs/offline_local_contract.yaml --root $Q --tracks lighthouse usc70 \
    --updates 200 --output runs/quick/offline
uv run python -m kartbridge.eval.q_probe --checkpoint runs/quick/offline/policy.pt --data $Q/rule --tracks lighthouse usc70 \
    --output runs/quick/q_probe.json

# Closed loop: a checkpoint on one track's 20 starts, and the pipeline on the three tracks of btr_original, then the report
uv run python -m kartbridge.eval.evaluate --checkpoint runs/quick/student/student.pt --track lighthouse --controls policy straight \
    --output runs/quick/evaluate_student.json
uv run python -m kartbridge.eval.unseen pipeline --split btr_original --output runs/quick/pipeline -- \
    --teacher $T --road-model $B --mirror --odometry $O
uv run python -m kartbridge.eval.report --split btr_original --runs baseline=runs/quick/pipeline
```

Every command writes where its `--output` (or `--root`) says; `kartbridge.data.check` exits with an error when a log breaks a rule, and `kartbridge.eval.report` prints its measures and writes a file only with `--output`. `kartbridge.eval.unseen` prints a line when a track is done, about six minutes a track here; a track's log fills when its process ends, and `ps` shows it running meanwhile.

What to expect from the last two commands: the baseline pipeline completes about 40 of the 60 starts, all 20 on lighthouse and zengarden and none on hacienda, where it stops at about 0.45 of the lap. Its saved evaluation did the same (`experiments/road_reader_variants/results/stk/baseline/`; [benchmark.md](benchmark.md) 4.1 on run-to-run variation). The student has trained for a few thousand decisions only, so its score means nothing: two runs completed 9 and 0 of lighthouse's 20 starts. Driving straight completes none.

## 4. The benchmark's dataset

Train on the released collection, v1 ([benchmark.md](benchmark.md) section 3.1): six archives, about 14.5 GB. It is not public; it is available from the authors on request. Put the six files into one folder, then check and unpack them. Unpacking needs the `zstd` command (`sudo apt install zstd`) and about 22 GB. For v2, the kinds with masks: `--release v2`, checked without `--without-masks`.

```bash
uv run python tools/setup/unpack_dataset.py --archives ~/kartbridge_dataset_v1          # checks size and SHA-256 first
for kind in rule own scatter karts traffic own_traffic; do
  uv run python -m kartbridge.data.check --kind $kind --without-masks --output runs/data/contract/$kind.check.json
done
```

A new kind, or a new version of the release, is collected as follows, then packed by `tools/setup/pack_dataset.py`. Collect each kind on its splits, then check it. A kind skips the logs that exist, so a collection cut off is started again with the same command. Two collections may run side by side; each simulator holds 2.5 GB of RAM and its own game config folder.

Every kind asks for the masks, and the masks need the camera's matrices, which the official pystk2 wheel does not expose: four lines of its `pystk_cpp/state.cpp` are commented out. `tools/setup/build_pystk2_camera.sh` downloads pystk2 0.7.4's source from PyPI, checks its SHA-256, patches it (`tools/setup/patch_pystk2.py`), builds a wheel and installs it into `.venv`, 15 to 25 minutes on 8 cores; its header lists the Ubuntu packages it needs. `uv sync` and a plain `uv run` put the official wheel back, so collect with `uv run --no-sync`. Training on release v2 and every evaluation run on the official wheel.

```bash
bash tools/setup/build_pystk2_camera.sh
for kind in rule own scatter karts traffic own_traffic; do
  uv run --no-sync python -m kartbridge.data.collect --kind $kind
  uv run python -m kartbridge.data.check --kind $kind --output runs/data/contract/$kind.check.json
done
```

The six kinds are about 690,000 frames, 48 GB on disk with masks, 22 GB without, uncompressed so that training reads frames in place. The kinds `own` and `own_traffic` are driven by the pipelines of `dataset.json`'s `collectors`, which load four road models each; `own_traffic` downloads DINOv2 through `torch.hub` on first use. Keep it on a machine with room: on WSL the disk file grows with every write.

The reference recipes need their own frames: `fetch_addons.py --reference-only`, then the kinds `traffic_extra` and `scatter_extra`. The final four also need every kind collected at 280x150 into a folder of its own (`--width 280 --height 150 --root runs/data/contract_280x150`), read with `--root` by the recipe and `kartbridge.data.check`.

## 5. Training

Every command writes its checkpoint with the config inside it, and a report beside it where it has one. Long runs belong on a machine that stays on, inside `tmux`, through `tools/run/night_run.sh`: add-on tracks can crash the simulator, and the wrapper resumes the run from its last checkpoint without the track it died on, keeps `train.log` and `resumes.log` in the run's folder and copies the checkpoint every hour. Run again on an existing folder after a reboot, it continues with every track.

| What | Command | Time |
|---|---|---|
| Road models of a recipe, four seeds | `for seed in 831 832 833 834; do uv run python -m kartbridge.models.road_model --recipe configs/road_contract.yaml --seed $seed --output runs/road_models/contract/seed$seed.pt; done` | On a T4: from scratch on the rule's frames, about 40 minutes a seed; frozen DINOv2 on the final four's frames, 8 to 9 hours a seed |
| The teacher | `EXTRA="--steps 600000" bash tools/run/night_run.sh btr_geometry_teacher 831 runs/teacher/seed831` | About 1.5 hours, no rendering |
| The odometry | `uv run python -m kartbridge.models.odometry --output runs/odometry/seed831.pt`, and with `--shift` for another game | Not timed here |
| Pixel BTR under the contract | `bash tools/run/night_run.sh btr_rgb_contract 831 runs/rl/contract_seed831`, and seed 832; the original learner: `btr_rgb_contract_original` | About 17 hours a seed on a T4 for 3M decisions |
| The student | `MODULE=kartbridge.rl.distill CHECKPOINT=student.pt EXTRA="--teacher checkpoints/btr_geometry_teacher_seed831_600k.pt" bash tools/run/night_run.sh distill_student 831 runs/student/contract_seed831` | Not timed here; the first student was stopped at 856k of 1.5M decisions |
| The offline testbed | `uv run python -m kartbridge.rl.offline --config configs/offline_local.yaml --seed 831 --output runs/offline/local_seed831` | About 15 minutes on 13 tracks' logs held in memory; not timed on the contract's logs read from disk |

A road model on all 253 tracks with frames on disk (`frames_on_disk: true` in the recipe) needs little RAM; held in memory, three kinds of frames take about 11 GB. A training run holds about 6.5 GB of RAM and a simulator about 2.5 GB.

## 6. Scoring

The 30 unseen tracks, one process per track, the main score and the 2 s rule:

```bash
M="checkpoints/road_contract_seed831.pt checkpoints/road_contract_seed832.pt checkpoints/road_contract_seed833.pt checkpoints/road_contract_seed834.pt"
uv run python -m kartbridge.eval.unseen pipeline --output runs/eval/contract -- \
    --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt --road-model $M --mirror --odometry checkpoints/odometry_pose253_seed831.pt
uv run python -m kartbridge.eval.unseen pipeline --offroad-seconds beside --output runs/eval/contract_2s -- <the same>
uv run python -m kartbridge.eval.unseen policy --output runs/eval/pixel_contract_seed831 -- --checkpoint runs/rl/contract_seed831/policy.pt
uv run python -m kartbridge.eval.report --base contract --runs contract=runs/eval/contract pixel_seed831=runs/eval/pixel_contract_seed831
```

About two to three hours for a pipeline of scratch-trained road models on a T4, more with DINOv2 road models; a pixel policy is faster. A track that crashes the simulator is listed in the folder's `failed.txt`; run the command again to retry it. The report refuses a folder that lacks a track. Once a method is frozen, score it once on the final test tracks with `--split test`.

To compare with the contract's main method without training it, use its saved evaluations in `experiments/main_method/results/stk/`: `contract` is its four seeds, `contract_2seeds` its seeds 831 and 832, the base of a two-seed method. Its four road models are `checkpoints/road_contract_seed83*.pt`, and its offline regret is in `experiments/main_method/results/offline_regret/`; for a method of your own, put its road models in `M`.

```bash
uv run python -m kartbridge.eval.report --base contract_2seeds \
    --runs contract_2seeds=experiments/main_method/results/stk/contract_2seeds pixel_seed831=runs/eval/pixel_contract_seed831
```

Its Mario Kart Wii starts and races are in [experiments/mario_kart_wii](../experiments/mario_kart_wii/README.md).

Offline, before a closed loop:

```bash
uv run python -m kartbridge.eval.offline_regret --road-models $M --ensemble --output runs/studies/offline_regret/contract.json
uv run python -m kartbridge.eval.offline_regret --data runs/data/contract/own --road-models $M --ensemble --output runs/studies/offline_regret/contract_own.json
uv run python -m kartbridge.eval.standins --road-models $M --mirror --odometry checkpoints/odometry_pose253_shift_seed831.pt \
    --edits unchanged "image 8 rows up" "mkw hud" "mkw: 8 rows up, vehicle, hud" --output runs/studies/standins/contract.json
uv run python -m kartbridge.eval.q_probe --checkpoint runs/offline/local_seed831/policy.pt --tracks scotland snowtuxpeak abyss \
    --output runs/studies/q_probe/local_seed831.json
```

The offline regret takes a minute or two per set of models with a GPU that holds its batches; on a 6 GB laptop GPU the frozen-DINOv2 models are much slower. An offline gain does not always survive the closed loop, and the pipeline's own frames (`own`) follow the closed loop more closely than the rule's, so read both before a closed loop and decide in the closed loop.

Watch one episode, or save it as a film:

```bash
uv run python -m kartbridge.eval.watch --checkpoint checkpoints/btr_rgb_seed831_1100k.pt --track lighthouse --video runs/studies/btr.mp4
```

Mario Kart Wii: [mario_kart_wii.md](mario_kart_wii.md).

## 7. Where things go

| Folder | What goes there |
|---|---|
| `runs/data/addons/`, `runs/data/physics/` | The add-on tracks and the kart variants (section 2) |
| `runs/data/contract/<kind>/` | The contract's logs, one per track |
| `runs/road_models/`, `runs/odometry/`, `runs/teacher/`, `runs/rl/`, `runs/student/`, `runs/offline/` | Trained models, one folder per run, named by what the run is |
| `runs/eval/` | Closed-loop reports, one folder per method and split |
| `runs/studies/` | Offline scores and films |
| `checkpoints/` | Only the checkpoints the documents cite ([checkpoints/README.md](../checkpoints/README.md)) |
| `experiments/<study>/results/` | Copies of the reports each study quotes; `experiments/tables.json` recomputes its tables |

`runs/` and `assets/` are not tracked. A run's folder name says what it is (`runs/rl/contract_seed831`), not a code.
