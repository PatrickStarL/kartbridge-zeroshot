"""Procedural SuperTuxKart tracks: ordinary track folders that pystk2 loads like a shipped track.

`v1` writes the v1 tracks and, with `--edges 1`, the v2 tracks; `v3` adds scene styles, terrain, bridges, tunnels and
STK scene objects. A track is set by its number alone, which seeds it. `load_check` loads tracks in pystk2 to find
the ones that crash it; `tools/run/procgen_batch.sh` generates a batch in parallel and load-checks it.
"""
