# Depth Anything road models and generated tracks: results

Every number is one evaluation of two seeds (831 and 832) with mirror averaging. Brackets hold the 95% interval from resampling tracks (10,000 draws, seed 0, as the contract's `evaluation.json` sets). A difference is the paired difference from the comparison on the same tracks; an interval that crosses 0 does not separate the two.

The rows: estimated depth from Depth Anything V2 Small as the road model's input, alone or beside DINOv2 (the fusion), both under the contract; and four reference rows outside it, trained on this study's own collection E1 (three kinds of frames, 280×150): DINOv2 on that data, and DINOv2 on real plus generated tracks, on 253 generated tracks or on about 1000 generated tracks (`experiments/procgen/`).

## STK: 30 unseen tracks × 20 starts

The comparison is the contract's main method through its seeds 831 and 832 (440/600): by the contract's seed rule, a method with two seeds is compared with it.

| Row | Kind | Main score /600 | Mean progress | Difference from the main method | 2 s rule /600 | Difference under the 2 s rule (from the four seeds' 391) |
|---|---|---|---|---|---|---|
| Contract main method (2 seeds, the comparison) | contract | 440 [355, 518] | 0.857 | — | — | — |
| Contract main method (4 seeds) | contract | 438 [351, 517] | 0.858 | −2 [−14, +11] | 391 [304, 475] | — |
| **Estimated depth (Depth Anything)** | contract | 263 [173, 357] | 0.654 | **−177 [−256, −100]** | 128 [58, 206] | −263 [−352, −175] |
| **DINOv2 + estimated depth** | contract | **440 [358, 514]** | 0.837 | **+0 [−25, +30]** | 375 [285, 462] | −16 [−46, +17] |
| DINOv2 on the same E1 data | reference | 423 [335, 505] | 0.828 | −17 [−45, +10] | 388 [296, 477] | −3 [−30, +29] |
| Real + generated | reference | 431 [344, 511] | 0.837 | −9 [−31, +12] | 371 [276, 462] | −20 [−45, +2] |
| Generated, 253 tracks | reference | 361 [271, 447] | 0.763 | −79 [−125, −40] | 278 [194, 363] | −113 [−174, −59] |
| Generated, about 1000 tracks | reference | 398 [308, 481] | 0.798 | −42 [−88, −1] | 319 [227, 410] | −72 [−131, −18] |

The three rows with generated tracks, paired with DINOv2 trained on the same data (the E1 collection, 280×150): real + generated +8 [−11, +26], 253 generated tracks −62 [−109, −19], about 1000 generated tracks −25 [−71, +22].

## MKW: 32 tracks × 5 starts, zero-shot

| Row | Completed /160 | Mean progress | Difference from the main method (36) |
|---|---|---|---|
| Contract main method | 36 [19, 56] | 0.49 | — |
| Estimated depth | 22 [7, 40] | 0.37 | −14 [−27, −2] |
| **DINOv2 + estimated depth** | 45 [27, 65] | 0.51 | +9 [−2, +20] |
| DINOv2 on the same data | 35 [17, 55] | 0.45 | −1 [−12, +9] |
| **Real + generated** | **52 [30, 75]** | 0.50 | **+16 [+0, +33]** |
| Generated, 253 tracks | 41 [20, 64] | 0.49 | +5 [−8, +18] |
| Generated, about 1000 tracks | 31 [13, 52] | 0.45 | −5 [−17, +7] |

## Against the final four (a reference row, four seeds)

The final four is the row "The final four (113 extra tracks, 280x150)" of [docs/RESULTS.md](../../docs/RESULTS.md): STK 436/600, MKW 45/160. Paired differences, with the same resampling. These rows have two seeds, the final four has four.

| Row | STK /600 | Difference from 436 | MKW /160 | Difference from 45 |
|---|---|---|---|---|
| Estimated depth | 263 (44%) | −173 [−257, −92] | 22 (14%) | −23 [−38, −10] |
| DINOv2 + estimated depth | 440 (73%) | +4 [−28, +36] | 45 (28%) | +0 [−15, +14] |
| DINOv2 on the same E1 data | 423 (70%) | −13 [−39, +12] | 35 (22%) | −10 [−24, +2] |
| Real + generated | 431 (72%) | −5 [−21, +10] | 52 (32%) | +7 [−9, +23] |
| Generated, 253 tracks | 361 (60%) | −75 [−126, −30] | 41 (26%) | −4 [−24, +15] |
| Generated, about 1000 tracks | 398 (66%) | −38 [−88, +9] | 31 (19%) | −14 [−31, +1] |

## Notes

- The evaluations ran on three machines. The reference rows' main score, all of MKW and 10 tracks of the fusion's main score ran on a team member's machine (WSL, D3D12 rendering). The fusion's other 20 tracks, the 2 s rule of the two contract rows and the main score of the 253 and 1000 generated tracks ran on an AWS g5.xlarge (EGL). The main score of DINOv2 on the same data and the 2 s rule of the four reference rows ran on a third machine. The contract's main method itself was evaluated on the cloud machine.
- The two contract rows train on the contract's dataset v1 (six kinds of frames, five augmentations, 8 epochs). The reference rows use the E1 data (three kinds of frames, 280×150), which is outside the contract.
- The two rows with estimated depth train on depth computed beforehand (`tools/run/depth_logs.py`) and compute it from the RGB frame in the closed loop; the two paths were checked on the CPU to give the same output.
- The MKW comparison is `results/mkw_reference/comparison/contract/tracks.json` (36/160).
- `make_results.py` copied the rows from `runs/eval` into this folder. `stk/<row>/` holds the 20 starts of each unseen track (`<row>_2s` for the 2 s rule), and `mkw/<row>/` the 160 Mario Kart Wii starts. The row folders keep the names of the runs:

| Folder | Row |
|---|---|
| `jianuo_depth_anything` | Estimated depth |
| `jianuo_dinov2_depth_anything` | DINOv2 + estimated depth |
| `ref_b_dino` | DINOv2 on the same E1 data |
| `ref_d_mix` | Real + generated |
| `ref_d_proc253` | Generated, 253 tracks |
| `ref_d_proc1k` | Generated, about 1000 tracks |
