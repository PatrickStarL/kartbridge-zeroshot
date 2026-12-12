# The benchmark

The benchmark is the contract every method in this repository follows. Every method trains on the same tracks, the same kinds of labelled frames and the same augmentations, and is scored by the same evaluation. This document states those rules. Three files hold them, and the code reads them from there:

| File | What it fixes |
|---|---|
| [`configs/contract/splits.json`](../configs/contract/splits.json) | Which tracks train, which are unseen, which are the final test, and the pinned files of every add-on track |
| [`configs/contract/dataset.json`](../configs/contract/dataset.json) | The kinds of labelled frames, how each is collected, the karts and the collectors, the augmentations, the per-episode conditions of online methods |
| [`configs/contract/evaluation.json`](../configs/contract/evaluation.json) | The evaluation's settings, the measures, the interval, the seeds, the rule for the final test tracks, and the Mario Kart Wii score |

`tests/test_contract.py` checks that the three files agree with each other and with every config in `configs/`. Section 7 says how to change the contract. Results obtained under other rules are marked as references in [experiments/](../experiments/README.md).

## 1. The task

The task is the same for every method and is not part of what a method may change.

- **Game and kart.** SuperTuxKart 1.5 through PySuperTuxKart2 0.7.4, the kart tux, no opponents at evaluation.
- **Decisions.** One decision every 0.1 s of game time.
- **Actions.** Five steering levels, `[-1, -0.4, 0, 0.4, 1]`, always at full throttle. No brake, drift, items or rescue (`kartbridge/env/source.py`, `controls`).
- **What a policy reads.** At test time a policy reads the observation only. For a policy that reads frames, the observation is the last four RGB frames, rendered at 320x180 and shrunk to 140x75 by area averaging (12x75x140). The position, the speed, the centerline and the on-road flag are privileged. Rewards, end conditions, start preparation, logs and training labels may use them; a test-time policy never does. A method that trains on privileged labels says so.
- **Training reward and training end conditions.** These belong to a method and are in its config (`source.reward`, `source.offroad_seconds`). Two rewards are in use. The original BTR baseline and the offline testbed's `global` setting pay progress per lap fraction with a discount of 0.997. The teacher, pixel BTR on the 253 tracks and the other offline settings pay progress per metre with a discount of 0.97. A method reports which it uses.

## 2. Tracks

| Split | Tracks | Use |
|---|---|---|
| `train` | 253: 249 add-on tracks and 4 built-in ones | Every method trains on these, or on a subset it names |
| `unseen_builtin` | 6: scotland, snowtuxpeak, lighthouse, hacienda, zengarden, abyss | Scored; never trained on |
| `unseen_addon` | 24 add-on tracks | Scored; never trained on |
| `unseen` | the two above, 30 tracks | The evaluation's tracks (section 4) |
| `test` | cornfield_crossing, snowmountain | Each frozen method once (section 4.4) |
| `btr_original` | lighthouse, hacienda, zengarden | Only the original BTR baseline, a reference outside the contract |
| `protected_versions` | 15 add-on tracks | Older or edited versions of an unseen or test track; never used |
| `extra_reference_only` | 113 tracks | Not in the contract; only the reference recipes `road_varied_4_29` and `road_final_280x150` used them |

**How the pool came about.** Of 534 approved add-on tracks, 288 load and let the fixed steering rule drive half a lap from two of five starts. With 4 built-in tracks that makes 292. The 15 protected versions were then taken out: older or edited versions of the six built-in unseen tracks and the two test tracks, found by name and lap length. The 24 unseen add-on tracks were drawn at random from the tracks the rule drives from all five starts, leaving out any whose name or lap length looked like a version of another track. That leaves 253.

**Pinned files.** Every add-on track in `splits.json` names its revision, the archive it was downloaded from and a SHA-256 of its unpacked folder. `tools/setup/fetch_addons.py` downloads exactly those archives and refuses a folder whose hash differs. The development machine and the cloud machine downloaded the same index (2026-11-16, same MD5), so every result in [experiments/](../experiments/README.md) is on these files. The licences differ per track; each folder keeps its own licence file. We use the tracks locally and do not redistribute them.

**Known limitations of the splits**, kept as they were trained:

- Three unseen add-on tracks have a numbered track of the same name in `train`: `bebelious-circuit-1` (`bebelious-circuit-2` trains), `cyberpark-x-3` (`cyberpark-x`, `cyberpark-x-2`) and `metal-island-2` (`metal-island`). They are other tracks with other lap lengths, but probably by the same author and with the same look. `splits.json` lists them under `same_series`.
- Lap length alone does not identify a version: 19 training tracks lie within 0.5% of an unseen or test track's lap length, which is about what chance gives among 253 tracks.
- The 30 unseen tracks are a development set. Since 2026-11-18 every choice of frames, encoders, speed, recipe and resolution was made by looking at them, so the scores of the methods chosen there are biased upwards. Only the two test tracks are untouched, and two tracks are close to two trials (section 4.3).

## 3. Data

### 3.1 The kinds of frames

A log holds one kind of frames of one track: `<root>/<kind>/<track>.npz`, with `root` = `runs/data/contract`. `python -m kartbridge.data.collect --kind <kind>` writes it with the settings below and nothing else. Every collection uses the environment of `configs/btr_rgb.yaml` (its reward parts, end conditions and steering levels) and the game data `runs/data/physics/stk-1.5`, the add-on tracks with the kart variants. Frames are 140x75; the seed is 831, combined with a CRC of the track name, so that a track's log does not depend on which other tracks are collected.

| Kind | Tracks | Frames per track | Who drives | Kart, delay, opponents |
|---|---|---|---|---|
| `rule` | train and unseen | 800 | Pure pursuit on the true road | tux, 0, none |
| `own` | train and unseen | 400 | The pipeline `rule_only_four` | tux, 0, none |
| `scatter` | train | 200 | The kart put down off the line, then pure pursuit | tux, 0, none |
| `karts` | train | 400 | Pure pursuit | a training kart, 0 to 2 decisions, none |
| `traffic` | train | 400 | Pure pursuit | a training kart, 0 to 2, four AI karts ahead |
| `own_traffic` | train | 400 | The pipeline `dinov2_three_kinds_four` | a training kart, 0 to 2, four AI karts ahead |
| `traffic_extra`, `scatter_extra` | extra_reference_only | 400, 200 | as `traffic` and as `scatter` with the training karts | reference only, not in the contract |

- **Driving with the rule.** Pure pursuit aims at the centerline `8 + 0.3 × speed` metres ahead. Each decision has a 5% chance to start a burst of 3 to 9 decisions of one random steering level, which puts the kart off the line. Episodes start at placed starts that step through the lap by 0.618 of a lap, so any number of starts covers the lap evenly. An episode runs until it ends.
- **Scattered frames.** In one race, the kart is put down again and again further along: up to 90% of the half road width off the centerline, turned up to 40° from the road, and moving at 6 to 18 m/s. Pure pursuit with the same bursts then drives it for 10 decisions, each stretch its own episode.
- **Pipelines that drive** (`collectors` in `dataset.json`). `rule_only_four` is the four road models trained on the rule's frames only (`checkpoints/road_rgb253_seed83*.pt`), with mirror averaging, and the teacher at a constant 14 m/s. `dinov2_three_kinds_four` is the four frozen-DINOv2 road models on three kinds (`checkpoints/road_rgb253_combined_dinov2_seed83*.pt`), with mirror averaging, the teacher, and the speed the odometry `checkpoints/odometry_pose253_seed831.pt` reads. These are the settings the frames were first collected with, so these checkpoints are part of the dataset.
- **Karts.** The 50 training karts of `dataset.json`: the 14 stock karts and 36 variants that scale a stock kart's turn radius, engine power and top speed (`tools/setup/physics_variants.py`, seed 831). A delay of d decisions means each steering reaches the kart d decisions after it was chosen.
- **What a log holds.** Per row: the newest frame (stacks of four are rebuilt from the rows before, repeating an episode's first frame); the road ahead, five centerline points at 5, 10, 12.5, 20 and 30 m in the kart's frame (`LOOKAHEADS`); whether the kart is on the road; the lap fraction; the action; the reward parts; how the transition ended; the pose (position, front, speed); the kart, its delay and the number of opponents; and what a banana left on the kart. All of these are labels or logs, never inputs.
- **Masks.** Every kind asks for them (`seg: true` in `dataset.json`): four planes per frame from `kartbridge.env.seg_labels` (the road, the kart driven, the other karts, the sky), each the share of the pixel its class covers. They are computed from geometry (the depth buffer, the camera matrices, the centerline) while the frames are collected, since a mask cannot be added afterwards. They are labels: a reader may take them as a derived channel (section 5), and a segmenter trains on them alone. They cost 40 KB a frame. Collecting them needs pystk2 built with a camera patch (`tools/setup/build_pystk2_camera.sh`, [setup.md](setup.md) section 4); training on release v2 does not.
- **Masks that hold no road.** On old-star-track the depth buffer lacks the track (81% of the pixels read the far plane); on aquadromo the road is transparent water over a seabed 16 m below. No threshold recovers the road. `kartbridge.env.seg_labels.holds_road` is the rule (under 5% of the picture is road while the kart is on the road in over half its frames); a segmenter leaves such tracks out; their frames still serve frame readers.
- **Validation.** The last 15% of each training log validates; training reads the first 85%.
- **Labels that are not finite.** About one frame in 80,000 on the add-on tracks has a road label that is not finite. Every learner here leaves such rows out; new code that trains on labels must do the same.
- **Bananas.** The tracks keep their bananas. A kart that drives over one gets a bomb, an anvil or a parachute, which shows in the frames and changes how it drives. The logs mark those frames (`attachment`); the contract keeps them.

**The dataset is a released collection: v1, and v2 with masks.** Rendering is not pixel-reproducible between runs, so two collections by the same commands are not the same frames. Every method therefore trains on a release of `dataset.json`, one archive per kind with its size and SHA-256 pinned, unpacked by `tools/setup/unpack_dataset.py` ([setup.md](setup.md) section 4). `release`, v1, is the six kinds collected on 2026-11-28 on the cloud machine; the contract main method and its ablations trained on it. `release_v2` is the same kinds collected again with masks on 2026-11-29 and 2026-11-30, packed by `tools/setup/pack_dataset.py`; [experiments/mask_readers_v2](../experiments/mask_readers_v2/README.md) trains on it. A result names its release, and v1 and v2 are two collections. Check the logs of v1 with `--without-masks`. Collecting again is for new kinds or a new version of the release, not for a method's own copy. A collection, released or new, must pass the same rules: `python -m kartbridge.data.check --kind <kind>` fails when a track lacks its log, or when a log has another number of frames, another frame size, or karts, delays or opponents outside its kind. Beside that it reports coverage (frames on the road, the share in each quarter of the lap, refused starts, labels that are not finite, frames with an attachment), for which the contract sets no limit. Compare two methods on one collection; a result trained on another collection says so.

### 3.2 Augmentations

A method lists the augmentations it uses (`augment` in its config or recipe). They are applied at training time, to every sample of a batch, in this order, whatever order the method lists them in (`kartbridge/data/augment.py`):

| Name | What it does |
|---|---|
| `mirror` | Half of the samples are flipped left to right. The labels flip with them: the road's lateral coordinate changes sign, the steering action becomes its mirror level, the student's target distribution is reversed, the odometry's sideways motion and turn change sign |
| `shift_zoom` | The image is zoomed in by a factor drawn from [1, 1.25] and moved up or down by up to 11% of its height, the edge rows repeated; never sideways, since a sideways shift looks like an offset from the road. The labels stay |
| `color_mix` | Each output channel becomes a random convex mix of the three input channels, blended with the identity by a random share; then a gain from [0.6, 1.4] and an offset from [-0.15, 0.15] of full scale |
| `vehicle` | On half of the samples, one of 4096 pre-drawn vehicles (two ellipses and a box, 14 to 30% of the width and 30 to 60% of the height) over the bottom middle |
| `console_hud` | On half of the samples, one of 4096 pre-drawn overlays like a console racer's HUD: text-like strips at the top, a large rank number in a bottom corner, name tags and a minimap drawn as a thin curve |

The same transform is applied to all four frames of a stack and, for a Q-network, to both observations of a transition. The overlays are drawn once, at 140x75, from the training seed, and scaled to larger frames. `vehicle` and `console_hud` are drawn from the look of one Mario Kart Wii frame; the stand-ins that test them use overlays cut from that frame, which training never draws (`kartbridge/eval/standins.py`). The odometry's own augmentations are fixed in its code: the mirror and the colour mix, and with `--shift` the shift and zoom.

### 3.3 Online methods

A method that drives in training (pixel BTR, the student) cannot read the logs. Under the contract it trains on the `train` split with the same augmentations and drives the same karts, delays and opponents in the shares the dataset has them (`online_conditions` in `dataset.json`, `source.conditions: contract` in a config). Each episode draws one condition by weight: tux alone (1400 of 2600 frames: `rule`, `own`, `scatter`), a training kart with a delay (400: `karts`) or that with four opponents (800: `traffic`, `own_traffic`).

## 4. Evaluation

### 4.1 The starts

Each track has 20 fixed starts: 4 places on the lap times 5 short perturbations before the handover (`kartbridge/eval/evaluate.py`).

- **Places.** The `validation` panel hands over at 0, 20, 40 and 60% of the lap, the `test` panel at 10, 30, 50 and 70%; the two share no start. The unseen tracks use `validation`, the test tracks `test`.
- **Getting there.** Pure pursuit on the true road drives the kart from the grid to the place. This part is privileged and not scored. `kartbridge/env/pursuit.py` must not change, or every start moves.
- **Perturbations.** Full left for 1 decision, left 2, straight 3, right 2, full right 1.
- **Scoring.** From the handover, a start succeeds after one lap of progress. It fails when the progress does not grow by 0.5 m for 5 s (stalled), when the position jumps by more than max(5 m, 3 × speed × 0.1 s) in one decision (teleport), or after 3000 decisions (time limit). Leaving the road does not end a start in the main score; the score with the 2 s rule (2 s off the road fails) is reported beside it.
- **Settings.** Every policy is evaluated with tux, no delay, no opponents, 0.1 s decisions and these limits, whatever it was trained with (`evaluation.json`, `driving`).
- **References.** Random steering and driving straight take over from the same physical states; the evaluation checks that they do.

Rendering is not pixel-reproducible between runs: short episodes reproduce exactly, long ones diverge. On a training track the same policy completed 16, 20 and 19 of 20 starts in three runs. Never read a difference of one or two starts on one track. Another machine moves a track's score further: compare methods evaluated on one machine, and read the 30 tracks together.

### 4.2 The measures

On the 30 unseen tracks, 600 starts (`kartbridge/eval/report.py`):

- **Completed starts** out of 600, and the **completion rate**.
- **Mean progress**: the highest progress of a start in laps, averaged over the starts.
- Each with its **95% interval**: a percentile bootstrap over tracks, 10,000 draws with seed 0. The 20 starts of a track agree far more often than independent trials would; 600 starts carry about as much information as 40 independent ones. So the interval redraws whole tracks, not starts.
- **Comparing two methods**: on the same tracks, the difference of each measure, with its 95% interval from the same redraws for both. A difference whose interval excludes 0 is a difference on tracks like these; otherwise the report gives the interval and leaves it there.

These documents do not define a track as passed by a threshold of starts, and do not use verdict words; they give the measures and their intervals.

### 4.3 Seeds

A pipeline method's road models are two training seeds (831, 832), averaged; a final candidate, and the main method, has four (831 to 834). Two methods are compared at the same number of seeds: a four-seed method meets a two-seed one through the average of its seeds 831 and 832. Online RL methods and the student train at least two seeds, each evaluated on its own, and both numbers are reported. A result that rests on one seed says so. Two seeds of one road model recipe differ about as much as two network structures, and averaging more seeds was the largest single gain found during development, so a comparison at unequal seed counts measures the averaging, not the method.

### 4.4 The final test tracks

cornfield_crossing and snowmountain are scored once per method, after the method is frozen, with the `test` panel. Nothing is chosen on these results. Two tracks are close to two trials, so a difference on them is not a difference between methods.

### 4.5 Mario Kart Wii

Mario Kart Wii is scored zero-shot only: no frame, label or measurement of the game is used before the test. No method is chosen on it: methods are chosen on STK, and Mario Kart Wii reports each method once, on all 32 tracks and on the game's easier and harder 16 (its first two cups of each series, and the other two). The protocol and its measures are in [mario_kart_wii.md](mario_kart_wii.md) section 5 and in `evaluation.json`.

## 5. What a method may change, and what it reports

A method may change the network, the encoder, the learner, the training budget, and its training reward and training end conditions. It may use a subset of the contract's kinds of frames and of its augmentations. It may not change the action space, the decision interval, the evaluation, or the splits, and it may not train on data outside the contract: another kind of frames, more tracks, or another game's frames make a new contract (section 7) or a reference outside it.

**A derived channel is part of the reader.** A method may read, beside the frames, planes that a frozen model computes from the same observation (a segmenter's masks, estimated depth). The observation stays the four RGB frames, so the reader changes, not the data. The model that computes the planes must be inside the contract: frozen from outside, as DINOv2 is, or trained on the contract's frames alone. A recipe names the channel (`derived: {kind, checkpoint}`), the checkpoint carries it and the result reports it. It runs on every frame of every training step, at the method's cost; only the convolutional trunks read it.

A result reports:

1. the config or recipe file, and which kinds, augmentations and conditions it uses;
2. the seeds, and each seed's numbers;
3. `kartbridge.eval.report` on the 30 unseen tracks: the three measures with intervals, and the difference from the base it is compared with, both main score and 2 s rule;
4. which collection of the data it trained on, if not the one its base trained on;
5. anything privileged it trained on.

## 6. What is checked and what is chosen

### 6.1 Checked

| Fact | How it was checked |
|---|---|
| This code reads the logs and the road models as the code that trained them did | On the same 140x75 frames, the offline regret of the baseline's four road models is identical to the earlier code's, to the last digit, on the rule's and on the pipeline's own frames; on 32 stacks of frames the readings of a DINOv2 road model at 140x75 and at 280x150, of a scratch one, of the mirror-averaged reader over four DINOv2 and over four scratch models, and of the odometry are identical too (2026-11-28) |
| The pinned archives give the installed tracks | Downloaded again and hashed: usc70 and jungle_1 match their SHA-256 (2026-11-28) |
| The development machine and the cloud machine trained on the same add-on files | Their add-on indexes have the same MD5 |
| The kart variants are the same on every machine | `tools/setup/physics_variants.py` run in a new folder wrote a `variants.json` identical to the one the dataset was collected with, and its 50 training karts are the dataset's list (2026-11-28) |
| The tracked teacher is the one that drove the collections | Its weights equal those of the run's 600k policy |
| The tracked odometries are the ones the results used | Their weights equal those of the runs that produced the saved results |
| The slim DINOv2 checkpoints read as the full ones | `tools/setup/slim_checkpoint.py` compares both on random frames before writing |
| The interval is that of tracks, not of starts | `tests/test_report.py`: thirty all-or-nothing tracks give the interval of 30 trials |
| Both observations of a transition get one augmentation | `tests/test_augment.py` |
| The online conditions have the dataset's shares | `tests/test_contract.py`, `tests/test_augment.py` |
| The scoring rules (progress, stall, teleport, off road, one lap from the handover) | `tests/test_protocol.py` |

### 6.2 Chosen or assumed

| Choice or assumption | Why | What else was possible | Where to change it |
|---|---|---|---|
| 140x75 frames for every method | The baseline, pixel BTR and most earlier studies use them; pixel BTR at 280x150 costs about four times as much | 280x150 reads better offline, but the final four at 280x150 were not better in closed loop ([experiments/road_reader_variants](../experiments/road_reader_variants/README.md)) | `dataset.json` `frame`, a new contract |
| Only the 253 tracks, not the 113 extra | The 113 are tracks the rule cannot drive half a lap; their centerlines are often broken, and so is a progress reward on them | The reference recipes `road_varied_4_29` and `road_final_280x150` trained road models on them | `splits.json`, a new contract |
| The six kinds of frames, in these amounts | They are the frames of the varied recipe (`road_varied_4_29`) without the extra tracks | Other amounts; frames driven by the game's AI (not used) | `dataset.json` `kinds` |
| Two kinds are driven by fixed earlier road models | So that every method trains on the same frames | Each method drives its own (a DAgger step per method) | `dataset.json` `collectors` |
| Online methods drive the dataset's shares of karts, delays and opponents | So that pixel BTR sees what the road models see | tux alone, as the pixel run of [experiments/baselines](../experiments/baselines/README.md) | `source.conditions` in a config |
| The main score lets the kart leave the road | Decided on 2026-11-17; the 2 s rule is reported beside it | The 2 s rule as the main score | `evaluation.json` `offroad_seconds` |
| Bananas stay | Removing them changes the tracks' files and every earlier number | Edit the tracks' scene files in a copy of the game data | a new contract |
| The 30 unseen tracks remain the evaluation set although they are a development set | No other tracks the rule can drive are left out of training | A new held-out set from tracks outside the 292 | `splits.json` |
| DINOv2 comes from `torch.hub` as `facebookresearch/dinov2` at its current main branch, with the published ViT-S/14 weights | The road models freeze it, and the tracked checkpoints leave its weights out | Pin the hub repository to a commit; ship the weights. A change on that branch could change the readings, though the weights file is fixed | `kartbridge/models/road_model.py`, `DinoFrames` |
| A derived channel is the reader's input, not a kind of frames | The observation is unchanged; the frozen model's training data must be the contract's frames | A contract version with `masks` and `depth` as kinds, collected to match | `kartbridge/models/derived.py`, section 5 |
| Road models of two seeds per method, four for a final candidate | Half the compute; comparisons stay at equal seed counts | Four for every method | `evaluation.json` `seeds` |
| No method is chosen on Mario Kart Wii, and it is not split into a development and a test half | Difficulty there belongs to the track (two runs of one method rank the 32 tracks with a Spearman correlation of 0.98, frame-reading methods with each other 0.6 to 0.9); 16 tracks give no completed start to any pipeline run; a 16-track half moves a method's completion rate by 0.07 to 0.15 whichever half it is | A development half to choose on; halves balanced by difficulty | `evaluation.json` `mkw` |
| The interval is a percentile bootstrap over tracks | Tracks are the unit of independence here | A mixed model of starts within tracks; a Wilson interval over starts would be too narrow | `kartbridge/eval/report.py` |

## 7. Changing the contract

A change to a contract file is a new version of the contract. Change the file, `tests/test_contract.py` and this document in one commit. In the experiments' READMEs, mark the results obtained under the earlier version. Changing `LOOKAHEADS` in `kartbridge/env/geometry.py` or the collection code changes every label and means collecting the data again. Changing `kartbridge/env/pursuit.py` moves every evaluation start.

## 8. Terms

| Term | Meaning |
|---|---|
| Start | One of the 20 fixed evaluation starts on a track: four places on the lap, five short perturbations before the handover |
| A start succeeds | The policy drives one lap of progress from where it took over |
| Main score | Leaving the road does not end a start; stalling for 5 s, a jump in position and the time limit still end it as a failure. The 2 s rule is reported beside it |
| Unseen tracks | The 30 tracks no method trains on: 6 built-in and 24 add-on tracks |
| Final test tracks | cornfield_crossing and snowmountain, scored once per frozen method |
| Kind of frames | One way of collecting labelled frames: `rule`, `own`, `scatter`, `karts`, `traffic`, `own_traffic` (section 3.1) |
| Road model | A network that reads the last four frames and gives five centerline points ahead of the kart (5, 10, 12.5, 20 and 30 m) |
| Teacher | BTR trained on the true road ahead and the speed instead of frames; in the pipeline it reads the road models' road and the odometry's speed |
| Odometry | A network that reads the kart's motion and speed from the frames |
| Pipeline | Road models, the odometry and the teacher together: a method that reads frames only |
| Mirror averaging | Each frame is also read mirrored left to right, and the readings are averaged |
| Regret | The offline score of `kartbridge.eval.offline_regret`: how much lower the teacher's Q on the true road is for the action it picks on a model's reading than for its best action |
| Interval | The 95% percentile bootstrap over tracks of section 4.2 |
| Zero-shot | In Mario Kart Wii: nothing of the game was used before the test |
| Reference | A method kept for comparison that does not follow the contract ([experiments/](../experiments/README.md)) |
