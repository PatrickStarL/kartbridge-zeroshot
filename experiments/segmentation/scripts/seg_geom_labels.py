"""Can all four mask classes be built from geometry alone, without the game's label pass? Check in the old game.

Run with the old venv:
    E:/kartbridge_cache/venv_pystk_old/Scripts/python.exe -I scripts/seg_geom_labels.py

Why: pystk2 0.7.4 (STK 1.5, the team's version) gives no working instance labels, but does give the depth buffer,
the centerline with its widths, and each kart's location, heading and size; its camera matrices are wired but
commented out (pystk_cpp/state.cpp, PyPlayer::update), a 4-line patch. If geometry alone reproduces the old game's
labels here, the same code makes labels in STK 1.5 once that patch is in.

Geometric labels, from depth buffer + camera matrices + track + kart state only:
  sky    depth buffer at the far plane (>= SKY_DEPTH)
  kart   unprojected point inside an oriented box around a kart: its size from Kart.size, grown by KART_MARGIN_M,
         from the kart's location down by KART_BELOW_M to up by size[1] * KART_UP (the driver sits above the body)
  track  unprojected point within half the road width of the nearest centerline segment (height band VERTICAL_M),
         not kart, not sky (scripts/seg_label_check.drivable)
  background  the rest
Compared per class with the old game's labels (instance >> 24: 1 kart, 2 track; sky = type 0 or far depth, as
scripts/seg_collect.observe). Reports per-class IoU over frames of AI driving on the six held-out tracks, and overlays.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg_label_check import drivable, project, segments, unproject  # noqa: E402

CACHE = Path(os.environ.get("KARTBRIDGE_CACHE", "E:/kartbridge_cache"))
OUT = Path(__file__).resolve().parent.parent / "results" / "seg_geom_labels"
TRACKS = ["lighthouse", "hacienda", "zengarden", "snowtuxpeak", "scotland", "abyss"]
SKY_DEPTH = 0.9999
KART_MARGIN_M = 0.25
KART_BELOW_M = 0.4
KART_UP = 2.0
CLASSES = ["background", "track", "kart", "sky"]


def kart_mask(points, karts):
    inside = np.zeros(len(points), dtype=bool)
    for k in karts:
        loc = np.asarray(k.location, dtype=np.float64)
        fwd = np.asarray(k.front, dtype=np.float64) - loc
        fwd[1] = 0
        fwd /= max(np.linalg.norm(fwd), 1e-9)
        right = np.cross([0., 1., 0.], fwd)
        w, h, l = (float(x) for x in k.size)
        d = points - loc
        inside |= ((np.abs(d @ right) <= w / 2 + KART_MARGIN_M) & (np.abs(d @ fwd) <= l / 2 + KART_MARGIN_M)
                   & (d[:, 1] >= -KART_BELOW_M) & (d[:, 1] <= h * KART_UP + KART_MARGIN_M))
    return inside


def geometric(depth, view, projection, track_segs, karts):
    h, w = depth.shape
    sky = depth >= SKY_DEPTH
    pts = unproject(depth.astype(np.float64), view, projection, "-11")
    kart = kart_mask(pts, karts).reshape(h, w) & ~sky
    road, _ = drivable(pts, *track_segs)
    road = road.reshape(h, w) & ~sky & ~kart
    cls = np.zeros((h, w), np.uint8)
    cls[road], cls[kart], cls[sky] = 1, 2, 3
    return cls


def labelled(instance, depth):
    types = (instance >> 24).astype(np.uint8)
    sky = (depth >= SKY_DEPTH) | (types == 0)
    cls = np.zeros(types.shape, np.uint8)
    cls[(types == 2) & ~sky] = 1
    cls[types == 1] = 2
    cls[sky] = 3
    return cls


def colour(cls):
    pal = np.array([[70, 70, 70], [230, 60, 60], [60, 200, 90], [60, 120, 230]], np.uint8)
    return pal[cls]


def main():
    import pystk
    OUT.mkdir(parents=True, exist_ok=True)
    gfx = pystk.GraphicsConfig.hd()
    gfx.screen_width, gfx.screen_height = 320, 180
    pystk.init(gfx)
    inter = {c: 0 for c in CLASSES}
    union = {c: 0 for c in CLASSES}
    per_track, rows = {}, []
    for name in TRACKS:
        cfg = pystk.RaceConfig(track=name, num_kart=3, laps=1, step_size=0.1)
        cfg.players[0].controller = pystk.PlayerConfig.Controller.AI_CONTROL
        race = pystk.Race(cfg)
        race.start()
        world, track = pystk.WorldState(), pystk.Track()
        track.update()
        segs = segments(track)
        ti = {c: 0 for c in CLASSES}
        tu = {c: 0 for c in CLASSES}
        kart_hits = 0
        for i in range(260):
            race.step()
            if i < 40 or i % 20:
                continue
            world.update()
            rd = race.render_data[0]
            depth = np.array(rd.depth)
            cam = world.players[0].camera
            view, proj = np.array(cam.view, dtype=np.float64), np.array(cam.projection, dtype=np.float64)
            g = geometric(depth, view, proj, segs, world.karts)
            t = labelled(np.array(rd.instance), depth)
            for c, name_c in enumerate(CLASSES):
                a, b = g == c, t == c
                ti[name_c] += int((a & b).sum())
                tu[name_c] += int((a | b).sum())
            px, py = project(np.asarray(world.players[0].kart.location), view, proj, depth.shape)
            kart_hits += int(0 <= py < depth.shape[0] and 0 <= px < depth.shape[1] and (g[max(py - 3, 0):py + 4, max(px - 3, 0):px + 4] == 2).any())
            if i in (100, 220):
                rgb = np.array(rd.image)
                rows.append(np.concatenate([rgb, colour(t), colour(g), colour(np.where(g == t, 0, 3).astype(np.uint8))], 1))
        race.stop()
        del race
        per_track[name] = {c: ti[c] / max(tu[c], 1) for c in CLASSES}
        per_track[name]["own_kart_found"] = kart_hits
        for c in CLASSES:
            inter[c] += ti[c]
            union[c] += tu[c]
        print(f"{name:12s} " + "  ".join(f"{c} {per_track[name][c]:.3f}" for c in CLASSES)
              + f"  own kart in geometric mask {kart_hits}/11", flush=True)
    pystk.clean()
    overall = {c: inter[c] / max(union[c], 1) for c in CLASSES}
    print("overall      " + "  ".join(f"{c} {overall[c]:.3f}" for c in CLASSES))
    (OUT / "summary.json").write_text(json.dumps({"overall": overall, "per_track": per_track,
                                                   "params": {"sky_depth": SKY_DEPTH, "kart_margin_m": KART_MARGIN_M,
                                                              "kart_below_m": KART_BELOW_M, "kart_up": KART_UP}},
                                                  indent=1))
    Image.fromarray(np.concatenate(rows, 0)).save(OUT / "overlays.png")
    print("rows of overlays.png: RGB | game labels | geometric labels | disagreement (blue)")


if __name__ == "__main__":
    main()
