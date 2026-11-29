# Segmentation vs DINOv2 vs RGB in STK 1.5, inside qilin's pipeline (2026-11-24 – 11-25)

Question: does feeding the road model the segmenter's masks, instead of RGB or frozen DINOv2 features, read the road
better on unseen tracks and drive better with qilin's teacher?

**Short answer.** Offline, predicted masks read the road best of the three inputs, on both seeds. In closed loop
DINOv2 drives best: 415/600 for the two-seed ensemble against 368 for masks and 343 for RGB. The gap comes from a few
tracks where a mask carries no information about direction: a road wider than the view has no visible edge, and
the mask removes the walls and scenery that DINOv2 still sees. Masks next to DINOv2 (a fusion reader, 2026-11-26,
last section) do not change the closed loop either: 416 vs 415 for two seeds. The structure stays qilin's: DINOv2
reader → teacher.

**Depth Anything (2026-11-28, section "Depth Anything").** Depth next to the masks closes the masks' gap: 428/600
against 368 (more in 99.5% of track redraws), with metal-island-2 3 → 18 and abyss 0 → 14. Against DINOv2 it is a
tie (428 vs 415, more in 72.8% of redraws; 7 tracks better, 8 worse). Depth next to DINOv2 adds nothing (412). So
two mid-level representations without any pretrained visual features drive as well as DINOv2, failing on
different tracks; the reader stays DINOv2.

## Setup

Everything except the frames given to the road model is qilin's (`qilin/algo-generalization`):

- Game: STK 1.5 / pystk2 0.7.4 on an AWS T4 (Ubuntu 24.04). The pystk2 camera patch (`cloud/setup_instance.sh`)
  is needed only to compute the geometric masks; closed loop runs his unpatched observation path.
- Data (`scripts/seg_collect_stk15.py`, `cloud/collect_stk15.sh`): his `collect` on his 253 training tracks and his
  30 unseen tracks (6 built-in + 24 held-out add-ons), 400 frames each, plus geometric masks (track / kart / sky)
  from the depth buffer and the centerline.
- Broken labels: 8 training and 2 unseen tracks whose masks miss the road under the kart (checks in
  `stk15_pipeline.py:label_checks`, each checked by eye; `../spotcheck_stk15/`). They are left out wherever true
  masks are a target or an input (segmenter fitting and IoU, the true-mask copy in pseg_mix, the seg ceiling); their
  RGB frames, predicted masks and centerline targets are still used.
  - training: old-star-track, aquadromo, christoph---s-living-room, sector-5---mini, wet-pipes, crickets-were-here,
    yes-i-m-serious, bouncy-plungers
  - unseen: abyss, stadium-v
- Segmenter: our SegFormer-B0 fine-tuned from the old-game weights, 7000 steps. Two cross-fitted folds give the
  training tracks' predicted masks (the road model never trains on masks of frames the segmenter saw); a third model
  on all training tracks segments the unseen tracks and runs in closed loop.
- Road models (`stk15_pipeline.py road-train`): his `RoadNet`, `fit`, 4-frame stacks, mirror, Adam 3e-4, batch 64.
  - rgb: his RGB frames, colour mix, 16 epochs.
  - dino: his frozen DINOv2 ViT-S/14 at input scale 2, colour mix, 8 epochs (his 4.34 recipe).
  - pseg_mix: masks; every training track twice, once predicted and once true; 16 epochs.
  - seg: true masks only, 16 epochs. The ceiling of a perfect segmenter; offline only.
  - Seeds 831 and 832 for each.
- Closed loop (`stk15_pipeline.py probe`, `cloud/stages_stk15.sh`): his evaluate panel, 30 unseen tracks × 20
  starts, his 600k BTR geometry teacher, his odometry for the speed, mirror-averaged reading, no off-road limit.
  For mask models every frame goes through the segmenter first.

## Reproducing qilin on our machine

His own four 4.29 DINOv2 road models through `tools/run/teacher_probe.py`: **434/600, 19 tracks at ≥ 18/20**. His
record (`docs/records/4.29-varied-recipe.md`) is 428/600 and 19 tracks; the tracks he names match (hacienda 16 vs
13, abyss 13 vs 12, jungle_1 11 vs 10, stadium-v 2 vs 2). The teacher on the true road: 596/600. So the environment,
teacher, odometry and protocol are his.

## Segmenter

Track / kart / sky IoU, each model scored on tracks it did not train on:

| model | scored on | track | kart | sky |
|---|---|---|---|---|
| fold 0 | 123 training tracks | 0.82 | 0.81 | 0.71 |
| fold 1 | 122 training tracks | 0.83 | 0.80 | 0.67 |
| full | 28 unseen tracks | 0.84 | 0.82 | 0.74 |

Lowest on unseen tracks: dangerous-mini-plateau 0.52, grand-coastia 0.68, monandgo 0.68, lacer-trac 0.72.

## Offline reading on the 30 unseen tracks

Aim-point lateral error (m) and agreement of the teacher's steering level (5 levels) on the read road with the one
on the true road. The error leaves out metal-island-2, where it is NaN for every model (cause not checked; the
action columns are fine there).

| input | error 831 / 832 | same level 831 / 832 | within one level 831 / 832 |
|---|---|---|---|
| rgb | 2.17 / 2.12 | 0.549 / 0.541 | 0.896 / 0.892 |
| dino | 1.92 / 1.88 | 0.607 / 0.590 | 0.923 / 0.922 |
| predicted masks (pseg_mix) | **1.83 / 1.81** | **0.655 / 0.645** | **0.931 / 0.925** |
| true masks (seg, 28 tracks) | 1.32 / 1.28 | 0.723 / 0.707 | 0.956 / 0.955 |

Seeds agree within 2 points; the order rgb < dino < predicted masks < true masks holds on both.

## Closed loop

Starts completed out of 20 per track:

| track | rgb 831 | masks 831 | dino 831 | rgb 2 seeds | masks 2 seeds | dino 2 seeds | qilin 4.29 |
|---|---|---|---|---|---|---|---|
| lighthouse | 19 | 20 | 20 | 7 | 20 | 20 | 20 |
| hacienda | 0 | 15 | 20 | 0 | 18 | 20 | 16 |
| zengarden | 18 | 20 | 17 | 20 | 20 | 19 | 20 |
| snowtuxpeak | 0 | 1 | 0 | 0 | 0 | 3 | 2 |
| scotland | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| abyss | 20 | 0 | 19 | 16 | 0 | 18 | 13 |
| around-the-abandoned-house_1 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| baseball-field | 19 | 4 | 2 | 19 | 1 | 0 | 0 |
| battery-jumpscare | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| bebelious-circuit-1 | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| charmey | 15 | 20 | 20 | 20 | 20 | 20 | 20 |
| cyberpark-x-3 | 0 | 1 | 1 | 0 | 3 | 2 | 1 |
| dangerous-mini-plateau | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| dani-s-race-karting | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| grand-coastia--not-complete-- | 0 | 0 | 3 | 0 | 0 | 7 | 3 |
| inuksuk--alpine- | 18 | 20 | 20 | 18 | 20 | 20 | 20 |
| jungle-cave | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| jungle_1 | 0 | 3 | 7 | 9 | 0 | 3 | 11 |
| lacer-trac | 14 | 15 | 19 | 10 | 8 | 16 | 20 |
| metal-island-2 | 0 | 9 | 17 | 0 | 3 | 19 | 20 |
| monandgo | 13 | 16 | 19 | 16 | 20 | 20 | 19 |
| motorsport-land | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| night-by-the-sea | 0 | 1 | 4 | 0 | 3 | 4 | 5 |
| roving-city | 17 | 18 | 20 | 20 | 20 | 20 | 20 |
| rt2-sunset-speedway | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| salzfelden | 20 | 20 | 9 | 9 | 20 | 16 | 19 |
| stadium-v | 1 | 0 | 0 | 3 | 1 | 1 | 2 |
| supertux-raceway | 19 | 20 | 17 | 17 | 20 | 20 | 20 |
| usc70 | 0 | 10 | 10 | 0 | 14 | 7 | 20 |
| what-a-mesh | 18 | 19 | 17 | 19 | 17 | 20 | 20 |
| **total /600** | **351** | **372** | **401** | **343** | **368** | **415** | **434** |
| tracks ≥ 18/20 | 15 | 15 | 15 | 13 | 16 | 18 | 19 |

"2 seeds" is the 831 + 832 ensemble (readings averaged, as his RoadReader does); qilin 4.29 averages four.

How failed starts end (two-seed ensembles; stalled = 5 s without progress, mostly against a wall; teleport = fell
off and was put back):

| input | completed | stalled | teleport | time limit |
|---|---|---|---|---|
| rgb | 343 | 164 | 77 | 16 |
| masks | 368 | 139 | 73 | 20 |
| dino | 415 | 112 | 55 | 18 |
| qilin 4.29 | 434 | 93 | 56 | 17 |

Paired by track (sign test over tracks that differ; bootstrap over tracks of the difference in total starts):

| comparison | totals | first better / worse | sign p | 95% interval |
|---|---|---|---|---|
| masks vs rgb, seed 831 | 372 vs 351 | 16 / 3 | 0.004 | [−48, 83] |
| masks vs rgb, 2 seeds | 368 vs 343 | 10 / 6 | 0.45 | [−52, 103] |
| dino vs masks, 2 seeds | 415 vs 368 | 9 / 5 | 0.42 | [−1, 104] |
| dino vs rgb, 2 seeds | 415 vs 343 | 15 / 4 | 0.019 | [−1, 147] |
| qilin 4.29 vs dino, 2 seeds | 434 vs 415 | 9 / 6 | 0.61 | [−13, 57] |

## Why masks lose in closed loop

Each track where masks and DINOv2 differ by 5 starts or more was checked against the end reasons, where on the lap the
starts fail, the per-track offline scores, and the segmenter's masks drawn next to the true ones.

- **No road edge in view: metal-island-2** (masks 3, dino 19). The road is wider than the view, so the predicted
  and the true masks are both all track in the lower half. Direction can only come from the walls and scenery, which
  the mask removes. True masks do not read it better than DINOv2 offline (same level 0.667 vs 0.665, within one
  0.935 vs 0.948), so this is the representation, not the segmenter.
- **Probably the same: abyss** (masks 0, dino 18). The segmenter's masks are clean here, cleaner than the broken
  geometric labels. But the mask reader steers to an outer level 31% of the time against 6% for DINOv2 and RGB, and
  16 of 20 starts stall, most between 14% and 28% of the lap. Not checked frame by frame.
- **Segmenter errors: grand-coastia** (masks 0, dino 7). Track IoU 0.68, second-lowest of the unseen tracks; true
  masks read it much better than predicted ones (same level 0.80 vs 0.70/0.76). 12 of 20 starts fail in the first 9%
  of the lap. lacer-trac (8 vs 16) has low IoU too (track 0.72, sky 0.49), but true masks are no better there.
- **Not the reader: baseball-field** (masks 1, dino 0, qilin 0, rgb 19). The predicted masks match the true ones and
  masks read it better than RGB offline (0.60 vs 0.51 same level). Both DINOv2 pipelines fail it too, almost all by
  stalling; in qilin's records this track swings between 0 and 20.
- Where masks win: usc70 (14 vs 7) and salzfelden (20 vs 16), both with clear road edges.

Offline accuracy is a mean over frames; closed loop fails on one wrong decision at the wrong corner, which is why the
two rankings differ.

## What this means for the structure

- Masks alone as the road model's input have a structural weakness: when no road edge is visible they carry nothing
  about direction, and the segmenter cannot fix that.
- The masks' offline advantage (best of the three inputs; true masks far better still) says they hold road
  information DINOv2's reader does not use. The question left is whether they help *next to* DINOv2.
- Next experiment: (A) average the dino and mask readers' readings (no training), and (B) a fusion reader, DINOv2 on
  RGB with the predicted masks as extra channels, two seeds. If B beats DINOv2 alone the structure is
  segmenter + DINOv2 → road head → teacher; if not, it is qilin's DINOv2 reader and segmentation is a negative result
  with the reason above. Result: B does not beat DINOv2 (next section).

## Masks next to DINOv2 (2026-11-26)

`cloud/stages_fusion.sh`, same protocol as above.

- **A. Mixed ensemble:** the two dino and the two pseg_mix models of above, every reading averaged (`probe` now takes
  road models of different inputs together). No training.
- **B. Fusion reader** (`stk15_pipeline.py FusionNet`, `--kind fusion`): qilin's frozen DINOv2 on the RGB frames as in
  dino (input scale 2); the cross-fitted predicted masks area-pooled to DINOv2's patch grid, through a 3×3 convolution
  to 64 channels, concatenated with the DINOv2 maps before his 1×1 convolution, 6×6 max pool and head. Colour mix on
  the RGB channels only. 8 epochs as dino; seeds 831 and 832. Training data: the 253 RGB logs with their predicted
  masks (no true-mask copy).

Offline on the 30 unseen tracks (error without metal-island-2):

| input | error 831 / 832 | same level 831 / 832 | within one level 831 / 832 |
|---|---|---|---|
| dino | 1.92 / 1.88 | 0.607 / 0.590 | 0.923 / 0.922 |
| fusion | 1.78 / 1.75 | 0.612 / 0.608 | 0.931 / 0.926 |
| predicted masks | 1.83 / 1.81 | 0.655 / 0.645 | 0.931 / 0.925 |

Closed loop:

| reader | starts /600 | tracks ≥ 18/20 |
|---|---|---|
| dino 831 | 401 | 15 |
| fusion 831 | 430 | 19 |
| dino 2 seeds | 415 | 18 |
| **fusion 2 seeds** | **416** | 18 |
| A: dino + masks, 4 models | 397 | 17 |
| qilin 4.29 (4 DINOv2) | 434 | 19 |

| comparison | totals | first better / worse | sign p | 95% interval |
|---|---|---|---|---|
| fusion vs dino, seed 831 | 430 vs 401 | 12 / 4 | 0.08 | [4, 57] |
| fusion vs dino, 2 seeds | 416 vs 415 | 5 / 7 | 0.77 | [−25, 30] |
| A vs dino, 2 seeds | 397 vs 415 | 4 / 9 | 0.27 | [−46, 6] |
| qilin 4.29 vs fusion, 2 seeds | 434 vs 416 | 9 / 4 | 0.27 | [−6, 43] |

Tracks where fusion (2 seeds) and dino (2 seeds) differ by 3 or more: usc70 16 vs 7, baseball-field 5 vs 0, jungle_1
5 vs 3 for fusion; grand-coastia 0 vs 7, abyss 15 vs 18, salzfelden 13 vs 16 for dino. Fusion 831 alone differs
from the ensemble by 5 or more on jungle_1 (10 vs 5), night-by-the-sea (7 vs 2) and salzfelden (19 vs 13).

Reading:

- **A loses to DINOv2 alone** (397 vs 415). Averaging recovers most of what masks lose (abyss 0 → 14) but drags
  DINOv2 down where masks are weak (metal-island-2 19 → 8). The same as qilin's averaging of DINOv2 and from-scratch
  readers: the mean does not keep each input's good tracks.
- **B reads slightly better offline and drives the same.** Fusion's error is lower than DINOv2's on both seeds
  (1.78 / 1.75 vs 1.92 / 1.88 m), and it no longer collapses on the mask's bad tracks (metal-island-2, abyss), so the
  masks do not hurt. But its two-seed closed loop equals DINOv2's (416 vs 415, sign p 0.77). Seed 831 alone looked
  better (430 vs 401, p 0.08); seed 832 took it back, so that gain was seed noise.
- The one track where fusion helps on both its runs is usc70 (15 and 16 vs 7), a track masks alone also win.
- **Decision:** the road reader stays qilin's DINOv2. Masks are not an improvement in this setup, alone or next to
  DINOv2. Fusion is not worse, so it remains an option if the segmenter gets better (true masks read far better
  offline: 0.72 same level vs 0.61) or if a later target needs masks (cross-game).

## Depth Anything (2026-11-28)

Question: masks lose where no road edge is visible (metal-island-2, abyss). Depth shows the walls; in the old game
Depth Anything + masks was the best reader (113/120, `results/seg_gt_ceiling/summary.md` on branch `ding`, which is
not copied here). Does it carry to STK 1.5, alone next to the masks or next to DINOv2?

`cloud/stages_da.sh`, same protocol and teacher as above. New in `stk15_pipeline.py`:

- `da`: Depth Anything V2-Small on every stored 140×75 frame (`runs/kb/da/<track>.npz`), the old game's recipe
  (relative inverse depth, scaled per frame by its maximum, uint8). Spearman with the renderer's depth on 50 frames
  per track (non-sky pixels): mean 0.958, median 0.977 over 283 tracks (`da/spearman.json`); lowest aquadromo 0.28 and
  old-star-track 0.41, both on the broken-label list.
- `dapseg_mix`: depth + segmenter masks, 4 channels per frame, from scratch; as pseg_mix every training track twice,
  once with predicted and once with true masks (same depth in both); 16 epochs; no colour mix.
- `fusion_da`: FusionNet with the depth beside DINOv2 in place of the masks (4 channels per frame); 8 epochs.
- Closed loop: Depth Anything (and the segmenter) run on every new frame, as in training (`DepthAnything`, `probe`).
  Other kinds' readers are unchanged; `ChannelReader` reads from-scratch models of any channel count.

Offline on the 30 unseen tracks (error without metal-island-2):

| input | error 831 / 832 | same level 831 / 832 | within one level 831 / 832 |
|---|---|---|---|
| dino | 1.92 / 1.88 | 0.607 / 0.590 | 0.923 / 0.922 |
| predicted masks | 1.83 / 1.81 | 0.655 / 0.645 | 0.931 / 0.925 |
| fusion (DINOv2 + masks) | 1.78 / 1.75 | 0.612 / 0.608 | 0.931 / 0.926 |
| **depth + masks** | **1.76 / 1.75** | **0.658 / 0.662** | **0.937 / 0.930** |
| DINOv2 + depth | 1.96 / 1.85 | 0.505 / 0.593 | 0.897 / 0.919 |

Closed loop, two-seed ensembles:

| reader | starts /600 | tracks ≥ 18/20 | stalled | teleport | time limit |
|---|---|---|---|---|---|
| rgb | 343 | 13 | 164 | 77 | 16 |
| predicted masks | 368 | 16 | 139 | 73 | 20 |
| DINOv2 + depth | 412 | 18 | 109 | 59 | 20 |
| dino | 415 | 18 | 112 | 55 | 18 |
| fusion (DINOv2 + masks) | 416 | 18 | 102 | 62 | 20 |
| **depth + masks** | **428** | **19** | **90** | 62 | 20 |
| qilin 4.29 (4 DINOv2, his recipe) | 434 | 19 | 93 | 56 | 17 |

| comparison | totals | first better / worse | sign p | 95% interval | first more in |
|---|---|---|---|---|---|
| depth + masks vs masks | 428 vs 368 | 9 / 5 | 0.42 | [12, 114] | 99.5% |
| depth + masks vs dino | 428 vs 415 | 7 / 8 | 1.00 | [−23, 55] | 72.8% |
| DINOv2 + depth vs dino | 412 vs 415 | 5 / 8 | 0.58 | [−50, 44] | 43.2% |
| qilin 4.29 vs depth + masks | 434 vs 428 | 9 / 6 | 0.61 | [−15, 27] | 69.4% |

"More in" is the share of 5000 redraws of the 30 tracks in which the first has more completed starts (qilin's rule to
replace a baseline: at least 90%).

Tracks where the three depth-related readers or DINOv2 differ by 3 or more (two-seed ensembles, /20):

| track | depth + masks | dino | DINOv2 + depth | masks |
|---|---|---|---|---|
| usc70 | 20 | 7 | 18 | 14 |
| jungle_1 | 13 | 3 | 16 | 0 |
| snowtuxpeak | 7 | 3 | 1 | 0 |
| salzfelden | 20 | 16 | 11 | 20 |
| lacer-trac | 17 | 16 | 19 | 8 |
| zengarden | 20 | 19 | 17 | 20 |
| abyss | 14 | 18 | 3 | 0 |
| grand-coastia | 0 | 7 | 3 | 0 |
| night-by-the-sea | 0 | 4 | 3 | 3 |

metal-island-2: depth + masks 18, dino 19, masks 3.

Reading:

- **Depth fixes the masks' blind spot.** With depth beside them the masks no longer fail on wide roads
  (metal-island-2 3 → 18, abyss 0 → 14), and the reader stalls least of all (90 stalled starts). This is the 99.5%
  gain over masks alone, the one clear result here.
- **Depth + masks ties DINOv2.** 428 vs 415 is below qilin's 90% rule (72.8%). The two fail on different tracks:
  depth + masks wins usc70, jungle_1, snowtuxpeak and salzfelden, DINOv2 wins grand-coastia (where the segmenter is
  weakest, IoU 0.68), abyss and night-by-the-sea. Taking the better of the two per track would give 450; no reader
  here does that.
- **Depth beside DINOv2 adds nothing**, as masks beside DINOv2 did not (412 and 416 vs 415), and reads worse offline
  (same level 0.505 / 0.593 vs 0.607 / 0.590). DINOv2's features seem to carry what the extra channel gives.
- Offline, depth + masks reads best of all inputs here, as masks alone did; this time the closed loop follows.
- snowtuxpeak, qilin's hardest held-out track, is again where depth helps most (7/20 vs 3), as in the old game (0 →
  15/20), though far from passing.
- **Decision:** the road reader stays DINOv2 for STK. Depth + masks is the candidate to test in Mario Kart Wii: it
  matches DINOv2 without pretrained visual features, and depth was the proposal's bridge between the games.

Seed 831 alone (the queues finished at 05:52 on 2026-11-29), for the seed-to-seed spread:

| reader | seed 831 /600 | tracks ≥ 18/20 | two seeds /600 | tracks ≥ 18/20 |
|---|---|---|---|---|
| rgb | 351 | 15 | 343 | 13 |
| predicted masks | 372 | 15 | 368 | 16 |
| DINOv2 | 401 | 15 | 415 | 18 |
| DINOv2 + masks | 430 | 19 | 416 | 18 |
| DINOv2 + depth | 406 | 16 | 412 | 18 |
| depth + masks | 420 | 17 | 428 | 19 |

| comparison, seed 831 alone | totals | first better / worse | first more in |
|---|---|---|---|
| depth + masks vs masks | 420 vs 372 | 11 / 6 | 99.9% |
| depth + masks vs dino | 420 vs 401 | 11 / 8 | 82.0% |
| DINOv2 + depth vs dino | 406 vs 401 | 8 / 6 | 60.1% |

On one seed depth + masks also beats the masks clearly and DINOv2 by a margin short of 90%; the two-seed
ensembles give the same reading. The DINOv2 + masks reader is the one that swings with the seed (430 alone, 416
for two), the depth + masks reader least (420 / 428).

## Limits

- Two seeds per input; single tracks swing by up to 20 starts between seeds (rgb on lighthouse 19 vs 7 with the
  second seed added), so per-track differences are noisy.
- Our road models are one recipe for all inputs; qilin's 4.29 models use his varied recipe and four seeds.
- Every closed loop was run once.
- The NaN aim error on metal-island-2 is not explained.

## Files

- `eval/<run>/<track>.json`: closed loop per track, with every start's end reason, progress and action counts.
- `road/<input>_seed<seed>.json`: offline scores per unseen track and on the training tracks' held-back frames.
- `seg/iou_*.json`: segmenter IoU per track.
- `label_checks_*.json`: the broken-label checks.
- `stages.log`: the run's timeline (both queues).
- `eval/dino_pseg_mix_831_832/`, `eval/fusion_831/`, `eval/fusion_831_832/`, `road/fusion_seed83*.json`: the
  2026-11-26 experiment.
- `eval/dapseg_mix_*`, `eval/fusion_da_*`, `road/dapseg_mix_seed83*.json`, `road/fusion_da_seed83*.json`,
  `da/spearman.json`: the 2026-11-28 Depth Anything experiment.
- Model weights: on the instance (`~/kb/qilin/runs/kb/road`, `seg`) and copied on 2026-11-29 to the local cache
  (`kartbridge_cache/runs/stk15_models/`, sha256 checked). Not in git.
