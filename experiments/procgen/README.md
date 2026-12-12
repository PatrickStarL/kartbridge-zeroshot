# procgen: a procedural SuperTuxKart track generator

Generates random SuperTuxKart tracks, to train driving policies that do not depend on particular tracks. The output is an ordinary STK track folder (`track.xml`, `scene.xml`, `quads.xml`, `graph.xml`, `materials.xml` and one `.spm` mesh), which pystk2 loads like an official track: physics, rendering and karts are the same, and track progress such as `distance_down_track` works as usual.

A track is set by its number alone (the number is the random seed): generating the same number again gives a byte-identical result.

![The nine scene styles of v3](docs/v3_biomes.jpg)

## Files

```
proc_track.py     v1 / v2 generator (--edges 1 for v2), and the geometry tools that v3 reuses
proc_track3.py    v3 generator (scene styles, terrain, bridges, tunnels, STK scene objects)
lib_sizes.json    per object of STK's scene-object library: bounding box, collision, animation; v3 uses it to place objects
lib_sizes.py      rebuilds lib_sizes.json: python lib_sizes.py lib_sizes.json
load_check.py     loads each track in pystk2 and drives 40 steps, printing START/OK, to find tracks that crash STK
generate.sh       parallel generation, then the load check of every track
docs/             preview images
```

## Usage

Requirements: pystk2 0.7.4 (the STK 1.5 data in `~/.cache/PySuperTuxKart2/1.5/data`, downloaded by pystk2 on its first run; the generator reads textures and the scene-object library from there) and numpy; matplotlib for the previews. Tested on Linux and WSL only.

```bash
cd experiments/procgen
bash generate.sh                     # v3: pv3_00000..pv3_01011 (1000 for training + 12 for validation), then the load check
N=24 JOBS=2 bash generate.sh         # try 24 tracks first
GEN=v2 PREFIX=pe bash generate.sh    # v2
python proc_track3.py --n 12 --start 0 --prefix pv3 --preview layouts.png   # generate alone and draw the top views
```

The tracks are written to pystk2's own track folder by default. After generation `pystk2.list_tracks()` lists them, and `RaceConfig(track="pv3_00042")` uses one directly. The load check writes `<data>/pv3_loadcheck.txt`; if it reports a CRASH, do not train on that batch.

On its first run `proc_track3.py` copies the skyboxes of a few tracks that are not evaluated into `data/textures/` (file names start with `procsky_`), so that later tracks can use them.

Our experiments trained on `pv3_00000`–`pv3_00999` and used `pv3_01000`–`pv3_01011` as the validation set of generated tracks.

## How a track is generated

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

Every version ends by writing the driveline (`quads.xml`, `graph.xml`) and two check lines, so that laps and progress are counted correctly.

v3 uses no model, skybox or track-specific texture of the 9 evaluation tracks (lighthouse, zengarden, hacienda, scotland, snowmountain, olivermath, black_forest, cocoa_temple, sandtrack). Its textures and scene objects come from STK's shared library, which the official tracks also use.

![A real track and v1, v2 and v3: frames and depth](docs/real_v1_v2_v3.jpg)

Top views of v3 layouts (the red dot is the start):

![v3 layouts](docs/pv3_layouts.png)

## Known issues

- **Textures that make STK quit.** Textures marked `ignore="Y"` in STK's `materials.xml` have no collision (for example `stklama_gravelRoad_a.png` and `stklama_roadSeparator_a.png`). When the start lies on such a surface, STK exits while loading (exit code 255, with no error message). `proc_track3.py` reads `materials.xml` when it starts and leaves all such textures out; the load check of `generate.sh` is a second safeguard. v1 and v2 have no such filter, but their texture tables hold none of these textures (checked against `materials.xml`).
- **Slow ground.** v3 sets the ground material to slow the kart down, so leaving the road costs speed; textures such as sand and snow also slow the kart in STK by themselves.
- **pystk2 allows one race per process.** `load_check.py` calls `race.stop()` between tracks.
- The official track `mines` crashes pystk2 0.7.4 with a segmentation fault; this is not caused by the generator.

## Results, in brief

One BTR training setup (12 parallel environments, 2 million steps, one seed), changing only the training tracks and the input. Evaluation: 9 real tracks, 8 three-lap races each, counting the races that finished three laps without getting stuck once.

| Training tracks | Input | 9 real tracks | The 5 of them that no model saw |
|---|---|---|---|
| 1000 v1 | DINOv2 features | 13/72 | 4/40 |
| 1000 v2 | DINOv2 features | 8/72 | 0/40 |
| 1000 v3 | DINOv2 features | 20/72 | 6/40 |
| 1000 v1 / v2 / v3 | Depth | 0 / 0 / 3 (of 72) | 0 / 0 / 3 (of 40) |
| 4 real tracks (control) | Depth | 23/72 | 7/40 |

Limits: one seed per configuration and 8 races per track, so a difference of a few races is noise. Models trained on generated tracks barely drive on olivermath (indoors, with no clear road on the floor) and sandtrack (the road has the colour of its surroundings). The training and evaluation code is not in this folder.
