# The kinds ablation of the contract's main method

qilin, 2026-11-29 to 11-30. Branch `qilin/contract-runs`.

## 1. Question

Do the three kinds of frames the main method adds to the baseline's three (other karts, steering delays, opponents ahead) change its score on the 30 unseen tracks? The ablation trains the main method's recipe on the baseline's three kinds only.

Read as written before the runs: the paired difference on the same tracks with its 95% interval, two seeds of the ablation against the main method's seeds 831 and 832 (CONTRACT.md section 4.3). A difference whose interval includes 0 is reported as not resolved.

## 2. What was run

- **Recipe.** `configs/road_ablation_kinds.yaml`: the main method's recipe (`configs/road_contract.yaml`: frozen DINOv2 ViT-S/14 on the 140x75 frames scaled up twice, all five augmentations, 8 epochs, frames read from disk) on the kinds `rule`, `own` and `scatter` of the release v1, the 253 training tracks. Only the kinds differ.
- **Seeds.** 831 and 832, averaged as one reader, with the teacher of 600k decisions, the mirror and the odometry `odometry_pose253_seed831.pt`. The base is the main method's seeds 831 and 832, evaluated again as a pair.
- **Machine.** The cloud machine (a T4), `runs/queue/contract_ablations.sh`: the two road models side by side from 11-29 23:28 to 11-30 05:18 (about 43 minutes an epoch), then the two 30-track evaluations side by side until 07:54, main score only. The queue's report step was past its 07:00 deadline and was run by hand.
- **Reports.** `results/stk_reference/ablation_kinds/` and `contract_2seeds/`. The road models are in the Drive folder `kartbridge_dataset_v1/contract_runs`.

## 3. What came out

**The 30 unseen tracks**, 600 starts, one evaluation each, main score.

| | Completed starts | Mean progress (laps) |
|---|---|---|
| Main method, seeds 831 and 832 | 440 of 600 [354, 518] | 0.857 [0.768, 0.936] |
| Kinds ablation, seeds 831 and 832 | 430 of 600 [334, 520] | 0.842 [0.742, 0.932] |
| Ablation minus main method | -10 [-46, +21] | -0.015 [-0.050, +0.015] |

- Both intervals include 0: on these tracks the three added kinds do not change the score by more than the intervals resolve.
- The main method's two seeds complete 440 starts, its four 438 (record [qilin-contract-main-method](qilin-contract-main-method.md)).

## 4. Commands

```bash
tmux new-session -d -s ablation_a "bash runs/queue/contract_ablations.sh a"     # and b; cloud machine
R=results/stk_reference
uv run python -m stk_algo.eval.report --base contract_2seeds \
    --runs contract_2seeds=$R/contract_2seeds ablation_kinds=$R/ablation_kinds
```

## 5. What limits it

- Two seeds of each, one evaluation; a second run of the same method differs by a few starts.
- The 30 unseen tracks are where the added kinds were chosen on the exploration branch, so a difference there is biased towards the main method.
- The added kinds (`karts`, `traffic`, `own_traffic`) cover other karts, steering delays and opponents; the 30 tracks are scored with tux, no delay and no opponents (CONTRACT.md section 4), so they do not test those conditions. Mario Kart Wii, where the kart and its dynamics differ, was not run for the ablation.
- Not run: the 2 s rule (handed to the team), the test tracks, the offline regret.
