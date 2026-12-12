# Saved evaluations

Copies of the evaluations the documents report, per track and per start, with only the fields the reports read.
Each copy names its original in `copied_from`. Run output itself stays in `runs/`, which is not tracked.

| Folder | What it holds | Read by |
|---|---|---|
| `stk_reference/<method>/` | The 20 starts of each of the 30 unseen tracks (and the test tracks) for every method of [docs/RESULTS.md](../docs/RESULTS.md) section 2; `report.json` is that section's report | `kartbridge.eval.report`; the commands are in RESULTS.md section 5 |
| `mkw_reference/comparison/<method>/` | The Mario Kart Wii comparison protocol: 32 tracks, 5 starts each | `tools/mkw/report.py`; RESULTS.md section 4 |
| `mkw_reference/race/` | The three-lap races of three methods, and the VS races that time the computer-controlled karts | `tools/mkw/report.py` |
| `track_erasure/` | The Q-probe and track-identity outputs of the track-erasure study | `tools/run/erasure_screen_read.py`; record [track-erasure-offline](../docs/records/track-erasure-offline.md) |
| [depth_anything_rows/](depth_anything_rows/summary.md) | Depth Anything road models and road models trained on generated tracks, on the 30 unseen tracks and in Mario Kart Wii | Its `summary.md`; `make_results.py` copied it |
| [mask_row/](mask_row/summary.md) | Road readers with segmentation masks, on the v2 collection: closed loop, paired comparisons, offline screen | Its `summary.md`, built by `make_results.py` |

The last two are outside the comparisons of RESULTS.md sections 2 to 4: each summary says what its rows rest on and
how they differ from the contract.
