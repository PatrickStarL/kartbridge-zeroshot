# Erasing the training track from pixel BTR's encoder (offline)

## Question

Pixel BTR's encoder can tell which training track a frame comes from. Does keeping it from doing so make the greedy policy steer more like a reference driver on the 30 unseen tracks? Three ways were tried: a track head that pushes the encoder, LEACE, and a mask on the far background. The rule for taking an arm online was written before the runs (2026-11-29).

- **Agreement:** the share of on-road frames where the greedy action is within one steering level of the rule's (`kartbridge.eval.q_probe`), first per track, then averaged over tracks.
- **Guard:** in each seed, agreement on every eighth training track (32 tracks) at least 90% of the control's in the same seed.
- **Taken online:** the three seeds' mean on the 30 unseen tracks above the control's best seed; for the confusion head and LEACE, also linear track identity below the control's in each seed.

## Method

The offline testbed of `configs/offline_local_contract.yaml` (`kartbridge/rl/offline.py`): the BTR learner on the logged transitions of the kind `rule` on the 253 training tracks, without driving, frames read from disk, the benchmark's five augmentations, the road head, 60,000 updates. Seeds 831, 832 and 833. Seven arms:

| Arm | What it changes | Control |
|---|---|---|
| `track_detach` | A track head on the encoder that only watches: no gradient reaches the encoder | none |
| `track_confuse` | The track head's confusion loss pushes the encoder, weight 0.1 (`kartbridge/rl/track_adversary.py`) | `track_detach` |
| `track_same` | The opposite push: the encoder is made to name the track better | `track_detach` |
| `mask_background` | 22% of the frame masked in training and at test time (`kartbridge/rl/input_mask.py`, `checkpoints/background_keep_140x75.pt`): far-background cells found in an earlier study on 15 tracks, filled with the mean training frame | `track_detach` |
| `erase_none` | The same seed's `track_detach` encoder frozen; only the Q head is trained again | `track_detach` |
| `erase_leace` | As `erase_none`, with LEACE on the encoder's features (`kartbridge/rl/track_eraser.py`) | `erase_none` |
| `erase_random` | As `erase_none`, with as many random whitened directions erased | `erase_none` |

LEACE and the random erasers were fitted on each seed's `track_detach` encoder, on every fourth stack of the 253 tracks' `rule` logs (50,600 stacks). Each erases 252 of the encoder's 1,152 feature directions. Track identity is a fresh linear probe on the policy's own features (with its mask or eraser), fitted on even episodes and scored on odd ones: 0 is chance, 1 is perfect.

## Configs and checkpoints

`configs/offline_local_contract_<arm>.yaml`, one per arm. The mask is `checkpoints/background_keep_140x75.pt`. The trained policies are not in this repository.

## Reproduce

`bash experiments/track_erasure/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the table below from the saved probes | Nothing beyond `uv sync` | Seconds |
| `train` | All seven arms, three seeds, then the probes (`tools/run/erasure_screen.sh`); each step skips what is done | The `rule` logs of release v1 | About 15 minutes a run, two lanes on one T4 |

## Results

Agreement in percent. Unseen: the 30 unseen tracks, by seed and the mean. Training: the 32 training tracks, mean of the seeds. Difference: against the arm's control on the 30 unseen tracks, in points, with the 95% interval over tracks and the tracks where the arm's mean is higher or lower.

| Arm | Unseen (831 / 832 / 833) | Mean | Training | Track identity | Difference | Higher / lower |
|---|---|---|---|---|---|---|
| `track_detach` | 88.4 / 89.6 / 87.5 | 88.5 | 88.3 | 0.66 | | |
| `track_confuse` | 87.4 / 88.7 / 86.6 | 87.5 | 87.4 | 0.54 | -0.9 [-1.5, -0.5] | 2 / 28 |
| `track_same` | 85.9 / 89.5 / 85.4 | 86.9 | 87.1 | 0.80 | -1.6 [-2.1, -1.0] | 3 / 26 |
| `mask_background` | 83.9 / 83.0 / 82.1 | 83.0 | 83.0 | 0.67 | -5.5 [-6.8, -4.2] | 2 / 28 |
| `erase_none` | 89.0 / 90.1 / 88.1 | 89.1 | 88.8 | 0.66 | +0.6 [+0.3, +0.9] | 24 / 6 |
| `erase_leace` | 80.2 / 82.8 / 80.1 | 81.1 | 80.6 | 0.003 | -8.0 [-9.3, -6.8] | 0 / 30 |
| `erase_random` | 82.4 / 84.0 / 80.8 | 82.4 | 82.8 | 0.59 | -6.7 [-7.7, -5.7] | 0 / 30 |

- Every seed of every arm keeps at least 90% of its control's agreement on the training tracks. The closest is `erase_leace` seed 833, at 90.1%.
- No arm's mean on the unseen tracks is above its control's best seed (89.6% for `track_detach`, 90.1% for `erase_none`). Every arm is below its control, and every interval excludes 0. By the rule, no arm goes online.
- The confusion head lowers track identity in every seed, from 0.66 to 0.54; LEACE removes it (0.003). Both lower agreement.
- The control agrees with the rule as often on the unseen tracks (88.5%) as on the training tracks (88.3%). On 253 tracks this measure shows no gap between seen and unseen tracks for erasure to close.
- LEACE lowers agreement 1.3 points more than as many random directions (81.1% against 82.4%). On these features, the directions that name the track carry some of what the Q head steers by.
- The mask does not lower track identity (0.67), and costs the most of the three ways on the unseen tracks.

## Limits

- Offline agreement only. The testbed's policies never drive; no arm was run in closed loop on the 30 unseen tracks or in Mario Kart Wii.
- One kind of frames (`rule`), one collection. The agreement is with the rule, a reference driver, within one level.
- Three seeds per arm. The 30 unseen tracks are a development set.
- One weight of the confusion loss (0.1). One random eraser was trained; a second draw was fitted but not trained.
- The mask's cells were not chosen again on the benchmark's tracks.
- The frozen-encoder arms start from `track_detach`, which is trained offline, not from an online pixel BTR.

## Files

| Path | What it holds |
|---|---|
| `results/q_probe/contract_<arm>_seed<seed>_{unseen,train}.json` | The Q probe of each policy on the 30 unseen tracks and on every eighth training track |
| `results/track_identity/` | The linear track-identity probe of each policy |
| `reproduce.sh` | The commands above |
