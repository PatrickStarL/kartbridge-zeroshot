# Generated tracks

## Question

Can procedurally generated SuperTuxKart tracks stand in for real ones, or add to them, when a road reader or a pixel policy must drive tracks it never saw?

## Method

**The generator** (`kartbridge/procgen/`) writes ordinary STK track folders (`track.xml`, `scene.xml`, `quads.xml`, `graph.xml`, `materials.xml` and one `.spm` mesh), which pystk2 loads like an official track: physics, rendering, karts and track progress are the same. A track is set by its number alone, the random seed; the same number gives a byte-identical track (`tests/test_procgen.py`). Three versions:

| Step | v1 | v2 | v3 |
|---|---|---|---|
| Layout | Grid 70% (the boundary of a random polyomino, its corners jittered and rounded, which gives S-bends, U-turns and hairpins), radial 30% (a closed spline through random polar control points); 500–1600 m long; drawn again when a bend is too tight or two parts of the track come too close | As v1 | The layout type is drawn first: grid 55%, figure-eight 20%, radial 25%. A layout that fails is drawn again within its type, so the shares do not drift; 500–1700 m long; a figure-eight may come close to itself only at its crossing |
| Width | 7–14 m, changing smoothly by at most ±25% | As v1 | 5.5–16 m (15% of the tracks are narrow roads of 5–7 m), with 0–3 narrowings to about 55–80% |
| Height | 80% of the tracks rise and fall by 0–15 m, with a maximum gradient of 8–18% | As v1 | 80% of the tracks rise and fall by 0–20 m, with a maximum gradient of 8–20% |
| Roadside | The road is level with the ground, with a shoulder sloping down to it; random wall segments | Embankments or cuttings beside the road, so that the edge shows in the depth image | v2's roadside and walls; 0–3 tunnels with portal facades; decorative overpasses; red-and-white or coloured kerbs (none, in bends only, or everywhere) |
| Crossings | None | None | The crossing of a figure-eight is a real bridge, with deck, railings and piers; the lower road passes underneath |
| Terrain | Flat | Flat | A height field: small hills beside the road, mountains 20–160 m away, and in some styles a lake or sea (touching the water resets the kart); the indoor style is one large room with floor, walls and ceiling |
| Appearance | Road, ground and wall textures picked at random from STK's shared textures | As v1 | Nine scene styles (forest, jungle, desert, snow, farm, city, beach, indoor, generic), each with its own road, ground and wall textures; 1–3 road surfaces per track, switching by segment |
| Objects | Boxes, pillars, simple trees | As v1 | Trees, bushes, houses, fences, street lamps and more from STK's scene-object library for the style (the models the official tracks use), in rows near the road and scattered further out; item boxes, bananas and nitro on the road |
| Sky and light | Random skybox, sun direction and colour, fog | As v1 | Four moods: day, sunset, dusk and overcast; skyboxes from tracks that are not evaluated, or a plain sky |

Every version ends by writing the driveline and two check lines, so that laps and progress are counted correctly. v3 uses no model, skybox or track-specific texture of the 9 tracks its BTR study evaluated on (lighthouse, zengarden, hacienda, scotland, snowmountain, olivermath, black_forest, cocoa_temple, sandtrack); its textures and objects come from STK's shared library.

![The nine scene styles of v3](media/v3_biomes.jpg)

![A real track and v1, v2 and v3: frames and depth](media/real_v1_v2_v3.jpg)

**Road models trained with generated tracks** (the `e1_*` rows). Four DINOv2 road models, two seeds each (831, 832), on a collection of their own, E1: three kinds of frames at 280x150, outside the benchmark's dataset. `e1_dinov2` trains on E1's real tracks; `e1_real_and_generated` adds generated tracks; `e1_generated_253` and `e1_generated_1000` train on 253 and about 1000 generated tracks only. They feed the main method's teacher and odometry with mirror averaging.

**Pixel BTR trained on generated tracks.** One BTR setup (12 parallel environments, 2 million steps, one seed), changing only the training tracks and the input. Evaluation: 9 real tracks, 8 three-lap races each, counting the races that finished three laps without getting stuck once.

## Configs and checkpoints

The generator needs no config: `kartbridge.procgen.v3 --n <count> --start <first> --prefix pv3`. The recipes of the E1 rows, the E1 collection, the trained road models and the BTR runs on generated tracks are not in this repository.

## Reproduce

`bash experiments/generated_tracks/reproduce.sh <step>`:

| Step | What it does | Needs | Time |
|---|---|---|---|
| `tables` | Recomputes the tables below from the saved results | Nothing beyond `uv sync` | A minute |
| `generate` | Generates v3 tracks pv3_00000 to pv3_01011 (1000 for training, 12 for validation) and load-checks each in pystk2; `N=24` for a quick try | pystk2's STK 1.5 data in `~/.cache/PySuperTuxKart2/1.5/data`, which pystk2 downloads on its first run | Not timed here |
| `preview` | Generates 12 v3 tracks and draws their top views | As `generate`, and matplotlib | Minutes |

The tracks are written into pystk2's own track folder, so `pystk2.list_tracks()` lists them and `RaceConfig(track="pv3_00042")` uses one. The benchmark's own tools read `assets/stk-1.5`, not that folder.

## Results

**The 30 unseen tracks, main score**, one evaluation each. Paired against DINOv2 on the same E1 collection:

<!-- table stk_unseen_e1: e1_dinov2 e1_real_and_generated e1_generated_253 e1_generated_1000 -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `e1_dinov2`: completed | Minus `e1_dinov2`: progress |
|---|---|---|---|---|
| `e1_dinov2` | 423 [334, 504] | 0.828 [0.729, 0.918] |  |  |
| `e1_real_and_generated` | 431 [343, 511] | 0.837 [0.736, 0.923] | +8 [-12, +26] | +0.009 [-0.023, +0.037] |
| `e1_generated_253` | 361 [273, 447] | 0.763 [0.658, 0.858] | -62 [-107, -18] | -0.065 [-0.119, -0.012] |
| `e1_generated_1000` | 398 [308, 481] | 0.799 [0.685, 0.898] | -25 [-70, +23] | -0.030 [-0.085, +0.031] |
<!-- /table -->

Against the main method's seeds 831 and 832, which train on the benchmark's own dataset:

<!-- table stk_unseen_two_seeds: contract_2seeds e1_dinov2 e1_real_and_generated e1_generated_253 e1_generated_1000 -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract_2seeds`: completed | Minus `contract_2seeds`: progress |
|---|---|---|---|---|
| `contract_2seeds` | 440 [354, 518] | 0.857 [0.768, 0.936] |  |  |
| `e1_dinov2` | 423 [334, 504] | 0.828 [0.729, 0.918] | -17 [-45, +10] | -0.029 [-0.063, +0.003] |
| `e1_real_and_generated` | 431 [343, 511] | 0.837 [0.736, 0.923] | -9 [-31, +12] | -0.020 [-0.049, +0.009] |
| `e1_generated_253` | 361 [273, 447] | 0.763 [0.658, 0.858] | -79 [-124, -39] | -0.094 [-0.144, -0.051] |
| `e1_generated_1000` | 398 [308, 481] | 0.799 [0.685, 0.898] | -42 [-87, +0] | -0.059 [-0.113, -0.011] |
<!-- /table -->

**The 2 s rule**, against the main method's four seeds:

<!-- table stk_unseen_2s: contract_2s e1_dinov2_2s e1_real_and_generated_2s e1_generated_253_2s e1_generated_1000_2s -->
| Run | Completed, of 600 | Mean progress (laps) | Minus `contract_2s`: completed | Minus `contract_2s`: progress |
|---|---|---|---|---|
| `contract_2s` | 391 [302, 474] | 0.800 [0.701, 0.888] |  |  |
| `e1_dinov2_2s` | 388 [296, 475] | 0.787 [0.681, 0.883] | -3 [-30, +29] | -0.013 [-0.046, +0.024] |
| `e1_real_and_generated_2s` | 371 [275, 460] | 0.774 [0.661, 0.874] | -20 [-46, +2] | -0.026 [-0.055, +0.001] |
| `e1_generated_253_2s` | 278 [193, 363] | 0.655 [0.542, 0.761] | -113 [-173, -58] | -0.145 [-0.212, -0.083] |
| `e1_generated_1000_2s` | 319 [226, 411] | 0.694 [0.569, 0.809] | -72 [-131, -19] | -0.105 [-0.184, -0.036] |
<!-- /table -->

**Mario Kart Wii, zero-shot**, 160 starts, against the main method:

<!-- table mkw_vs_contract: contract e1_dinov2 e1_real_and_generated e1_generated_253 e1_generated_1000 -->
| Method | Finish a lap, of 160 | Mean progress (%) | Easier 16, of 80 | Harder 16, of 80 | Minus `contract`: finish | Minus `contract`: progress (points) | Races finished, of 32 | Time over the CPU karts' median |
|---|---|---|---|---|---|---|---|---|
| `contract` | 36 [19, 56] | 49 [38, 60] | 26 [12, 42] | 10 [2, 21] |  |  | 6 (1 after a rescue) | 1.34 (on 6) |
| `e1_dinov2` | 35 [17, 55] | 45 [34, 56] | 27 [13, 43] | 8 [1, 19] | -1 [-12, +9] | -4 [-10, +2] | not run |  |
| `e1_real_and_generated` | 52 [30, 75] | 50 [38, 62] | 39 [23, 55] | 13 [1, 28] | +16 [+0, +33] | +1 [-5, +7] | not run |  |
| `e1_generated_253` | 41 [20, 64] | 49 [38, 60] | 23 [8, 41] | 18 [5, 32] | +5 [-8, +18] | +0 [-5, +5] | not run |  |
| `e1_generated_1000` | 31 [13, 52] | 45 [35, 55] | 22 [7, 39] | 9 [0, 21] | -5 [-17, +7] | -4 [-9, +2] | not run |  |
<!-- /table -->

- Adding generated tracks to real ones changes the STK score by less than the interval resolves (+8 [-12, +26] against `e1_dinov2`).
- Trained on 253 generated tracks alone, the road models complete 62 fewer STK starts than on E1's real tracks [-107, -18]. On about 1000 generated tracks they complete 25 fewer, with an interval that includes 0 [-70, +23].
- In Mario Kart Wii, `e1_real_and_generated` finishes 16 more starts than the main method; the lower bound of its interval is 0.

**Pixel BTR trained on generated tracks**, races finished:

| Training tracks | Input | 9 real tracks | The 5 of them that no model saw |
|---|---|---|---|
| 1000 v1 | DINOv2 features | 13/72 | 4/40 |
| 1000 v2 | DINOv2 features | 8/72 | 0/40 |
| 1000 v3 | DINOv2 features | 20/72 | 6/40 |
| 1000 v1 / v2 / v3 | Depth | 0 / 0 / 3 (of 72) | 0 / 0 / 3 (of 40) |
| 4 real tracks (control) | Depth | 23/72 | 7/40 |

## Limits

- The E1 rows train on their own collection at 280x150, outside the benchmark's dataset, so they are references. Two seeds and one evaluation each.
- The E1 rows ran on three machines with two rendering paths.
- The BTR study has one seed per configuration and 8 races per track, so a difference of a few races is within the noise. Its training and evaluation code is not in this repository. Models trained on generated tracks barely drive on olivermath (indoors, no clear road on the floor) and sandtrack (the road has the colour of its surroundings).
- Known issues of the generator:

  - **Textures that make STK quit.** Textures marked `ignore="Y"` in STK's `materials.xml` have no collision (for example `stklama_gravelRoad_a.png` and `stklama_roadSeparator_a.png`). When the start lies on such a surface, STK exits while loading (exit code 255, with no error message). `kartbridge.procgen.v3` reads `materials.xml` when it starts and leaves all such textures out; the load check of `tools/run/procgen_batch.sh` is a second safeguard. v1 and v2 have no such filter, but their texture tables hold none of these textures (checked against `materials.xml`).
  - **Slow ground.** v3 sets the ground material to slow the kart down, so leaving the road costs speed; textures such as sand and snow also slow the kart in STK by themselves.
  - **pystk2 allows one race per process.** `kartbridge.procgen.load_check` calls `race.stop()` between tracks.
  - The official track `mines` crashes pystk2 0.7.4 with a segmentation fault; this is not caused by the generator.

## Files

| Path | What it holds |
|---|---|
| `kartbridge/procgen/v1.py` | The v1 and v2 generator (`--edges 1` for v2), and the geometry tools that v3 reuses |
| `kartbridge/procgen/v3.py` | The v3 generator: scene styles, terrain, bridges, tunnels, STK scene objects |
| `kartbridge/procgen/library_sizes.json`, `library_sizes.py` | Per object of STK's scene-object library: bounding box, collision, animation; v3 places objects with it |
| `kartbridge/procgen/load_check.py` | Loads each track in pystk2 and drives 40 steps, to find tracks that crash STK |
| `tools/run/procgen_batch.sh` | Parallel generation, then the load check |
| `results/stk/<run>/`, `results/mkw/<run>/` | The 30 unseen tracks and the Mario Kart Wii starts of the E1 rows |
| `media/` | The figures above, and `pv3_layouts.png`, top views of v3 layouts |
| `reproduce.sh` | The commands above |
