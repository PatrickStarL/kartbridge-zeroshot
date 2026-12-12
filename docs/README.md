# Documentation of the framework

These documents describe the shared framework of KartBridge (`stk_algo`): one contract for the data, the methods and the evaluation, so that every result can be set beside every other. A short guide in Chinese is [README_zh.md](README_zh.md).

| Document | What it is for | Changes when |
|---|---|---|
| [CONTRACT.md](CONTRACT.md) | The rules: the task, the track splits, the dataset, the augmentations, the evaluation and the measures, what a method may change, what is checked and what is chosen | The contract changes (its section 7) |
| [USAGE.md](USAGE.md) | From a clone to a score: setup, a quick check on two tracks, the dataset, training, scoring | A command changes |
| [METHODS.md](METHODS.md) | Every method kept: what it is, which parts of the contract it uses, its config and checkpoints, in the contract or a reference | A method is added or changes status |
| [RESULTS.md](RESULTS.md) | Every number measured so far under the contract's measures, with intervals, and the index of the records | A result is added |
| [MARIO_KART.md](MARIO_KART.md) | Mario Kart Wii from a clone, zero-shot scoring only | The setup, a stage or a choice changes |
| [records/](records/README.md) | One frozen record per new study | Once, when the study is done |
| [RUN_LOG.md](RUN_LOG.md) | What ran when, on which machine | A run starts, stops or moves |

If you have ten minutes, read CONTRACT.md sections 1 to 4 and RESULTS.md section 2. To run something, start at USAGE.md section 3.

The exploration that led here is on the branch `qilin/algo-generalization` of the team's archive, which is not public: 39 records, a run log, the reasoning and the literature behind the choices, and code for every idea that was tried. This repository keeps the code the methods of METHODS.md need, and states the current rules; it does not repeat the history.

## How the documents are written

- **Current state** (CONTRACT, USAGE, METHODS, RESULTS, MARIO_KART, the READMEs): edited in place. When something changes, replace the sentence that says it instead of adding one after it.
- **Records** (`records/`): one study, one file, frozen once written; a later study that overturns it adds one status line at its top naming the new record. A record says what was asked, what was done, what came out, the commands, and what limits it.
- **Log** (RUN_LOG): newest first, one section per day, one or two lines per event.
- Each number has one home: a measurement in its record (or in RESULTS.md for the results copied from the exploration branch), its one-line conclusion in RESULTS.md. Other places name the record or the section.
- With every number, say what it rests on (seeds, tracks, one evaluation or several, offline or closed loop) and what limits it; say plainly what was not run or not checked. Give a difference with its interval. Do not define a track as passed by a threshold, and do not use verdict words; give the measures.
- Short, plain sentences, one idea to a sentence. Code, comments and these documents are in English; the Chinese guide is the one exception.

`tests/test_docs.py` fails when a document passes its budget below, when a record passes the record budget, when a record is missing from RESULTS.md section 6, or when the run log's days are out of order. When a budget fails, condense the document; raise a budget only with the branch owner.

| Document | Budget, characters |
|---|---|
| `README.md` (the framework's section) | 4,000 |
| `docs/README.md` | 7,000 |
| `docs/README_zh.md` | 4,000 |
| `docs/CONTRACT.md` | 26,000 |
| `docs/USAGE.md` | 16,000 |
| `docs/METHODS.md` | 12,000 |
| `docs/RESULTS.md` | 14,000 |
| `docs/MARIO_KART.md` | 22,000 |
| a record | 8,000 |

## Terms

| Term | Meaning |
|---|---|
| Start | One of the 20 fixed evaluation starts on a track: four places on the lap, five short perturbations before the handover |
| A start succeeds | The policy drives one lap of progress from where it took over |
| Main score | Leaving the road does not end a start; stalling for 5 s, a jump in position and the time limit still end it as a failure. The 2 s rule is reported beside it |
| Unseen tracks | The 30 tracks no method trains on: 6 built-in and 24 add-on tracks |
| Final test tracks | cornfield_crossing and snowmountain, scored once per frozen method |
| Kind of frames | One way of collecting labelled frames: `rule`, `own`, `scatter`, `karts`, `traffic`, `own_traffic` (CONTRACT.md 3.1) |
| Road model | A network that reads the last four frames and gives five centerline points ahead of the kart (5, 10, 12.5, 20 and 30 m) |
| Teacher | BTR trained on the true road ahead and the speed instead of frames; in the pipeline it reads the road models' road and the odometry's speed |
| Odometry | A network that reads the kart's motion and speed from the frames |
| Pipeline | Road models, the odometry and the teacher together: a method that reads frames only |
| Mirror averaging | Each frame is also read mirrored left to right, and the readings are averaged |
| Regret | The offline score of `stk_algo.eval.offline_regret`: how much lower the teacher's Q on the true road is for the action it picks on a model's reading than for its best action |
| Interval | The 95% percentile bootstrap over tracks of CONTRACT.md 4.2 |
| Zero-shot | In Mario Kart Wii: nothing of the game was used before the test |
| Reference | A method kept for comparison that does not follow the contract (METHODS.md) |
