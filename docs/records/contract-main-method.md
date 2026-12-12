# The contract's main method

qilin, 2026-11-28 to 11-30. Branch `qilin/contract-runs`.

## 1. Question

How does the contract's main method score on the 30 unseen tracks, on the two test tracks and in Mario Kart Wii, against the baseline and the references of the exploration branch? It is the base that every ablation of the contract is compared with, so its number is wanted whatever it is.

Read as written before the runs: the paired differences on the same tracks with their 95% intervals (CONTRACT.md section 4). A difference whose interval includes 0 is reported as not resolved, not as a gain or a loss.

## 2. What was run

- **Recipe.** `configs/road_contract.yaml`: the six kinds of frames of the release v1 on the 253 training tracks (559,130 frames), all five augmentations, a frozen DINOv2 ViT-S/14 reading the 140x75 frames scaled up twice, 8 epochs, frames read from disk. Record 4.29's recipe without its 113 reference-only tracks.
- **Seeds.** Four road models, 831 to 834, averaged as one reader, with the teacher of 600k decisions (`checkpoints/btr_geometry_teacher_seed831_600k.pt`) and the mirror. Speed from the odometry `odometry_pose253_seed831.pt` in STK and `odometry_pose253_shift_seed831.pt` in Mario Kart Wii.
- **Machines.** The cloud machine (a T4): the six kinds collected and checked from 11-28 21:40 to 23:03, the road models two side by side until 11-29 20:26 (about 78 minutes an epoch), then the 30 tracks with both off-road rules, the test tracks and the offline regret until 23:19 (`runs/queue/contract_main.sh`). The development machine: Mario Kart Wii, the comparison protocol and the races (`runs/queue/mkw_contract.sh`, `chain.sh race_rescue`).
- **Reports.** `results/stk_reference/contract/`, `contract_2s/`, `contract_test/`; `results/mkw_reference/comparison/contract/` and `varied/` (record 4.29's four), `results/mkw_reference/race/race_rescue_contract.json`. The road models and the offline regret are in the Drive folder `kartbridge_dataset_v1/contract_runs`.

## 3. What came out

**The 30 unseen tracks**, 600 starts, one evaluation; differences are paired on the same tracks.

| | Completed starts | Mean progress (laps) |
|---|---|---|
| Main method, main score | 438 of 600 [351, 517] | 0.859 [0.770, 0.936] |
| Main method, 2 s rule | 391 of 600 [302, 474] | 0.800 [0.701, 0.888] |
| Baseline minus main method | -11 [-92, +69] | -0.018 [-0.097, +0.066] |
| DINOv2 on three kinds minus main method | +18 [-13, +56] | +0.006 [-0.030, +0.044] |
| Record 4.29's four (113 extra tracks) minus main method | -10 [-36, +11] | -0.022 [-0.044, -0.004] |
| Final four (113 extra tracks, 280x150) minus main method | -2 [-26, +22] | -0.016 [-0.043, +0.009] |
| Pixel BTR on 253 tracks minus main method | -123 [-209, -35] | -0.110 [-0.200, -0.016] |
| Teacher on the true road minus main method | +158 [+81, +245] | +0.137 [+0.062, +0.225] |

- Against the baseline and every pipeline reference, the completed starts differ by less than the intervals resolve.
- The 113 extra tracks of record 4.29 did not raise the score on these tracks: with them, mean progress is 0.022 lower and the interval excludes 0. That pair also differs in its collection: 4.29's frames came from the exploration branch's earlier collection of the same kinds, the main method's from the release v1.
- The gap to the teacher on the true road, 158 starts, is what reading the road still costs.

**The test tracks**, scored once, 20 starts each: cornfield_crossing 4 of 20, mean progress 0.70; snowmountain 20 of 20. The final four scored 13 of 20 (0.86) and the baseline 0 of 20 (0.31) on cornfield_crossing. One track is close to one trial.

**Offline regret** (the teacher's regret on the read road, `kartbridge.eval.offline_regret`, the four models averaged): on the rule's frames 0.095 on the six built-in unseen tracks and 0.106 on the 24 add-on ones; on the pipeline's own frames 0.124 and 0.157. Driving straight: 0.35 on the rule's frames, 0.52 and 0.64 on the pipeline's own.

**Mario Kart Wii, zero-shot**, the comparison protocol (one lap from the grid, 5 starts on each of 32 tracks), intervals over the tracks:

| | Starts that finish a lap | Mean progress |
|---|---|---|
| Main method | 36 of 160 [19, 56] | 49% [38, 60] |
| Final four minus main method | +9 [-5, +25] | +1 point [-4, +7] |
| Minimap planner minus main method | -21 [-41, -3] | -21 points [-33, -10] |
| Pixel BTR on 253 tracks minus main method | -25 [-41, -11] | -21 points [-29, -13] |

By the game's groups: 26 of 80 starts [12, 42] and 60% on the easier 16, 10 of 80 [2, 21] and 37% on the harder 16. The three-lap races under the game's rules: 6 of 32 finished, one of them after a rescue; 36% of the race covered on average; 1.34 times the CPU karts' median time on the 6 (the final four: 6 of 32, 42%, 1.28).

**Record 4.29's four in Mario Kart Wii**, the comparison that isolates the 113 extra tracks, same protocol, run on 11-29 to 11-30 (`runs/queue/mkw_varied.sh`): 48 of 160 starts [28, 69], mean progress 51% [39, 63]. Minus the main method: +12 starts [-2, +26] and +3 points [-4, +9] on all 32 tracks; +7 [-5, +18] and +6 points [-4, +16] on the easier 16; +5 [-2, +13] and -1 point [-8, +6] on the harder 16. No interval excludes 0. In STK the same pair differs the other way in mean progress (-0.022 [-0.044, -0.004]), so the extra tracks do not show a difference of one sign in both games.

## 4. Commands

```bash
tmux new-session -d -s contract_a "bash runs/queue/contract_main.sh a"     # and b; cloud machine
R=results/stk_reference
uv run python -m kartbridge.eval.report --base contract --runs contract=$R/contract baseline=$R/baseline \
    dinov2_three_kinds=$R/dinov2_three_kinds varied_4_29=$R/varied_4_29 final_280x150=$R/final_280x150 \
    pixel_rl_clean253=$R/pixel_rl_clean253 teacher_true_road=$R/teacher_true_road
uv run python -m kartbridge.eval.report --base contract_2s --runs contract_2s=$R/contract_2s
MKW_MODELS=contract MKW_ROOT=/mnt/d/kartbridge_mkw bash tools/mkw/chain.sh zero_shot race_rescue
M=results/mkw_reference
uv run python tools/mkw/report.py compare --other $M/comparison/final --base $M/comparison/contract [--group easier|harder]
uv run python tools/mkw/report.py compare --other $M/comparison/varied --base $M/comparison/contract [--group easier|harder]
uv run python tools/mkw/report.py race --report $M/race/race_rescue_contract.json --vs $M/race/vs_final.json $M/race/vs_cpu_times.json
```

## 5. What limits it

- One evaluation of each method; a second run of the same method differs by a few starts. The references were evaluated on other days, on the exploration branch.
- The 600 starts carry about as much information as 40 independent ones (record 4.23); the intervals are wide for that reason.
- The 30 unseen tracks were looked at for every choice of the exploration branch; this recipe was chosen there, so its score on them is biased upwards. The test tracks are not.
- The comparison with record 4.29's four changes two things at once: the 113 tracks and the collection of the frames.
- Mario Kart Wii ran once; the races are one per track.
- Not run: seeds 833 and 834 alone, other teachers, a second evaluation.
