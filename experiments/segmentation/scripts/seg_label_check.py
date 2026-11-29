"""How well does old PySuperTuxKart's 'track' object type match the drivable road?

Run with the old venv (PySuperTuxKart 1.1.2, the only version whose instance labels work):
    E:/kartbridge_cache/venv_pystk_old/Scripts/python.exe -I scripts/seg_label_check.py

For each frame we build a second road mask from geometry that does not depend on mesh labels: every pixel is
unprojected with the depth buffer and the camera matrices, and called drivable when its world point lies within
half the road width of the centerline (in the ground plane) and within VERTICAL_M of the centerline height.
We report the IoU between the two masks and save overlays. Sanity checks: the kart's own location must project
onto pixels of type 'kart', and the depth convention is chosen by which one puts 'track' pixels near the road.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("KARTBRIDGE_CACHE", "E:/kartbridge_cache"))
OUT = CACHE / "tmp" / "seg_label_check"
TRACKS = ["lighthouse", "hacienda", "zengarden", "snowtuxpeak", "scotland", "abyss"]
VERTICAL_M = 2.0
TYPE_KART, TYPE_TRACK, TYPE_BACKGROUND = 1, 2, 3


def segments(track):
    nodes = np.asarray(track.path_nodes, dtype=np.float64)  # (S, 2, 3): start and end of each centerline segment
    widths = np.asarray(track.path_width, dtype=np.float64)[:, 0]
    return nodes[:, 0], nodes[:, 1], widths


def drivable(points, starts, ends, widths):
    """points (N, 3) world -> bool (N,): inside the road band of the nearest centerline segment in xz."""
    a, b = starts[:, [0, 2]], ends[:, [0, 2]]
    d = b - a
    length2 = np.maximum((d ** 2).sum(1), 1e-9)
    p = points[:, [0, 2]]
    best = np.full(len(points), np.inf)
    inside = np.zeros(len(points), dtype=bool)
    for chunk in range(0, len(points), 4096):
        q = p[chunk:chunk + 4096, None, :]
        t = np.clip(((q - a) * d).sum(2) / length2, 0, 1)
        nearest = a + t[..., None] * d
        dist = np.linalg.norm(q - nearest, axis=2)
        height = starts[:, 1] + t * (ends[:, 1] - starts[:, 1])
        dy = np.abs(points[chunk:chunk + 4096, 1, None] - height)
        # Among segments within the height band, the nearest in the ground plane decides.
        dist = np.where(dy < VERTICAL_M, dist, np.inf)
        k = dist.argmin(1)
        rows = np.arange(len(k))
        best[chunk:chunk + 4096] = dist[rows, k]
        inside[chunk:chunk + 4096] = dist[rows, k] <= widths[k] / 2
    return inside, best


def unproject(depth, view, projection, convention):
    h, w = depth.shape
    u, v = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, 1 - (np.arange(h) + 0.5) / h * 2)
    z = depth if convention == "01" else 2 * depth - 1
    ndc = np.stack([u, v, z, np.ones_like(z)], -1).reshape(-1, 4)
    world = ndc @ np.linalg.inv(view @ projection)
    return world[:, :3] / world[:, 3:4]


def project(point, view, projection, shape):
    clip = np.append(point, 1.0) @ view @ projection
    ndc = clip[:3] / clip[3]
    h, w = shape
    return int((ndc[0] + 1) / 2 * w), int((1 - ndc[1]) / 2 * h)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", nargs="+", default=TRACKS)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--every", type=int, default=25, help="simulation steps between captured frames")
    args = parser.parse_args()
    import pystk
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    gfx = pystk.GraphicsConfig.hd()
    gfx.screen_width, gfx.screen_height = 320, 180
    pystk.init(gfx)
    summary = {}
    for name in args.tracks:
        cfg = pystk.RaceConfig(track=name, num_kart=1, laps=1, step_size=0.1)
        cfg.players[0].controller = pystk.PlayerConfig.Controller.AI_CONTROL
        race = pystk.Race(cfg)
        race.start()
        world, track = pystk.WorldState(), pystk.Track()
        track.update()
        starts, ends, widths = segments(track)
        for _ in range(30):
            race.step()
        rows = []
        tiles = []
        for k in range(args.frames):
            for _ in range(args.every):
                race.step()
            world.update()
            rd = race.render_data[0]
            rgb = np.array(rd.image)
            types = (np.array(rd.instance) >> 24).astype(np.uint8)
            depth = np.array(rd.depth, dtype=np.float64)
            cam = world.players[0].camera
            view, projection = np.array(cam.view, dtype=np.float64), np.array(cam.projection, dtype=np.float64)
            kart = world.players[0].kart
            px, py = project(np.asarray(kart.location), view, projection, types.shape)
            kart_hit = 0 <= py < types.shape[0] and 0 <= px < types.shape[1] and \
                (types[max(py - 3, 0):py + 4, max(px - 3, 0):px + 4] == TYPE_KART).any()
            sky = depth >= 0.9999
            track_px = (types == TYPE_TRACK) & ~sky
            # Depth convention: the one that puts 'track' pixels closest to the centerline band.
            best_conv, best_inside, best_score = None, None, -1
            for conv in ("01", "-11"):
                pts = unproject(depth, view, projection, conv)
                inside, _ = drivable(pts, starts, ends, widths)
                inside = inside.reshape(types.shape) & ~sky
                score = inside[track_px].mean() if track_px.any() else 0
                if score > best_score:
                    best_conv, best_inside, best_score = conv, inside, score
            geo = best_inside & (types != TYPE_KART)
            lab = track_px
            inter, union = (geo & lab).sum(), (geo | lab).sum()
            rows.append({"frame": k, "iou": float(inter / max(union, 1)),
                         "label_in_geo": float((geo & lab).sum() / max(lab.sum(), 1)),
                         "geo_in_label": float((geo & lab).sum() / max(geo.sum(), 1)),
                         "geo_share": float(geo.mean()), "label_share": float(lab.mean()),
                         "convention": best_conv, "kart_projects_on_kart": bool(kart_hit)})
            if k % 3 == 0:
                over = rgb.copy()
                over[lab & ~geo] = (0.4 * over[lab & ~geo] + 0.6 * np.array([230, 60, 60])).astype(np.uint8)
                over[geo & ~lab] = (0.4 * over[geo & ~lab] + 0.6 * np.array([60, 120, 230])).astype(np.uint8)
                over[geo & lab] = (0.5 * over[geo & lab] + 0.5 * np.array([60, 200, 90])).astype(np.uint8)
                tiles.append(np.concatenate([rgb, over], 1))
        race.stop()
        del race
        Image.fromarray(np.concatenate(tiles, 0)).save(OUT / f"{name}.png")
        iou = np.array([r["iou"] for r in rows])
        summary[name] = {"iou_mean": float(iou.mean()), "iou_min": float(iou.min()),
                         "label_in_geo": float(np.mean([r["label_in_geo"] for r in rows])),
                         "geo_in_label": float(np.mean([r["geo_in_label"] for r in rows])),
                         "conventions": sorted({r["convention"] for r in rows}),
                         "kart_check": f'{sum(r["kart_projects_on_kart"] for r in rows)}/{len(rows)}',
                         "frames": rows}
        print(f'{name:12s} IoU {iou.mean():.2f} (min {iou.min():.2f})  label-in-geo {summary[name]["label_in_geo"]:.2f}  '
              f'geo-in-label {summary[name]["geo_in_label"]:.2f}  conv {summary[name]["conventions"]}  '
              f'kart check {summary[name]["kart_check"]}', flush=True)
    pystk.clean()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
