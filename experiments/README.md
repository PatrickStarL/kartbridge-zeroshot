# Experiments outside the framework

Each folder here is a study that does not run on this repository's framework (`kartbridge`). They keep their own code,
their own way to run and their own README. Their numbers come from their own evaluations, so they are not set beside
the numbers of [docs/RESULTS.md](../docs/RESULTS.md) without saying so.

| Folder | What it is | How it relates to the framework |
|---|---|---|
| [segmentation/](segmentation/README.md) | Segmentation masks and Depth Anything depth as the road reader's input, on STK 1.5: scripts, cloud queues and per-track results | A snapshot made before the framework existed. Its imports name the old module paths; its README has the table of where each module moved |
| [stk_btr/](stk_btr/README.md) | Wii-RL's BTR on SuperTuxKart: single-track, cross-track and multi-track runs, and a road-mask BTR trained on 1272 generated tracks and tested in Mario Kart Wii | Standalone: its own STK environment (1/15 s decisions, 20 actions), nothing imported from the rest of the repository. [SETUP.md](stk_btr/SETUP.md) gives its environment |
| [procgen/](procgen/README.md) | A procedural SuperTuxKart track generator (v1 to v3) that writes ordinary track folders for pystk2 | Standalone; the tracks it writes were used by `stk_btr/` and by the road models of `results/depth_anything_rows/` |

None of these folders is covered by `uv run pytest`, except that the links of their Markdown files are checked.
