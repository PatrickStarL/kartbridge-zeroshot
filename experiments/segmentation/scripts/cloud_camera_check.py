"""Does the patched pystk2 0.7.4 (STK 1.5) give correct camera matrices, and do geometric labels look right there?

Run on the cloud machine inside qilin's environment, after cloud/setup_instance.sh has built the patched wheel:
    uv run python ~/kb/scripts/cloud_camera_check.py --asset-root ~/kb/qilin/assets/stk-1.5 --out ~/kb/results/cloud_camera_check

Checks, on the 6 held-out tracks with the AI driving (as scripts/seg_geom_labels.py did in the old game):
  1. players[0].camera is set, and the own kart's location projects into the lower middle of the image.
  2. Which depth convention ("01" or "-11") puts unprojected pixels near the kart's ground: the right one makes the
     pixel under the kart's projection unproject to within a few metres of the kart.
  3. Geometric 4-class labels (scripts/seg_geom_labels.geometric): share of each class, and overlays to check by eye.
     The old game agreed with its own labels at sky 1.00, track 0.81-0.97, kart about 0.5; STK 1.5 has no working
     labels to compare with, so here the check is the overlays.
Writes summary.json and overlays.png (rows: RGB | geometric labels | RGB with the road tinted).
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg_geom_labels import CLASSES, colour, geometric  # noqa: E402
from seg_label_check import project, segments, unproject  # noqa: E402

TRACKS = ["lighthouse", "hacienda", "zengarden", "snowtuxpeak", "scotland", "abyss"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tracks", nargs="+", default=TRACKS)
    args = parser.parse_args()
    os.environ["SUPERTUXKART_DATADIR"] = str(args.asset_root.resolve())
    scratch = tempfile.mkdtemp(prefix="stk_")
    os.environ["XDG_CONFIG_HOME"], os.environ["XDG_CACHE_HOME"] = f"{scratch}/config", f"{scratch}/cache"
    import pystk2
    from PIL import Image

    args.out.mkdir(parents=True, exist_ok=True)
    gfx = pystk2.GraphicsConfig.ld()
    gfx.screen_width, gfx.screen_height = 320, 180
    gfx.render, gfx.display = True, False
    pystk2.init(gfx)
    report, rows = {}, []
    for name in args.tracks:
        # One kart: with 3 karts the camera followed another, standing kart (2026-11-24).
        cfg = pystk2.RaceConfig(track=name, num_kart=1, laps=1, step_size=0.1)
        cfg.players[0].controller = pystk2.PlayerConfig.Controller.AI_CONTROL
        # With AI_CONTROL the default camera mode (AUTO) gives the kart no camera of its own: the render and the
        # matrices then come from a camera that does not follow it (found 2026-11-24, 20-125 m off). ON fixes it.
        cfg.players[0].camera_mode = pystk2.PlayerConfig.CameraMode.ON
        race = pystk2.Race(cfg)
        race.start()
        world, track = pystk2.WorldState(), pystk2.Track()
        track.update()
        segs = segments(track)
        stats = {"frames": 0, "camera_none": 0, "kart_in_lower_middle": 0,
                 "ground_gap_m": {"01": [], "-11": []}, "share": {c: [] for c in CLASSES}}
        for i in range(260):
            race.step()
            # Every step, so the camera matrices are those of the frame just rendered.
            world.update()
            if i < 40 or i % 20:
                continue
            cam = world.players[0].camera
            stats["frames"] += 1
            if cam is None:
                stats["camera_none"] += 1
                continue
            rd = race.render_data[0]
            depth = np.array(rd.depth, dtype=np.float64)
            view, proj = np.array(cam.view, dtype=np.float64), np.array(cam.projection, dtype=np.float64)
            kart = np.asarray(world.players[0].kart.location, dtype=np.float64)
            h, w = depth.shape
            px, py = project(kart, view, proj, depth.shape)
            stats["kart_in_lower_middle"] += int(w * 0.3 <= px <= w * 0.7 and h * 0.5 <= py < h)
            # Just below the kart's projected centre is its body or the road right next to it.
            if 0 <= px < w and 0 <= py < h:
                y = min(py + 3, h - 1)
                for conv in ("01", "-11"):
                    pts = unproject(depth[y:y + 1, px:px + 1], view, proj, conv)
                    stats["ground_gap_m"][conv].append(float(np.linalg.norm(pts[0] - kart)))
            cls = geometric(depth.astype(np.float32), view, proj, segs, world.karts)
            for c, cname in enumerate(CLASSES):
                stats["share"][cname].append(float((cls == c).mean()))
            if i in (100, 220):
                rgb = np.array(rd.image)
                tint = rgb.copy()
                tint[cls == 1] = (0.5 * tint[cls == 1] + [115, 30, 30]).astype(np.uint8)
                rows.append(np.concatenate([rgb, colour(cls), tint], 1))
        race.stop()
        del race
        gaps = {k: float(np.median(v)) if v else None for k, v in stats["ground_gap_m"].items()}
        report[name] = {"frames": stats["frames"], "camera_none": stats["camera_none"],
                        "kart_in_lower_middle": stats["kart_in_lower_middle"], "median_gap_m": gaps,
                        "share": {c: float(np.mean(v)) if v else None for c, v in stats["share"].items()}}
        print(f"{name:12s} camera None {stats['camera_none']}/{stats['frames']}  kart in lower middle "
              f"{stats['kart_in_lower_middle']}  gap below kart 01 {gaps['01']}  -11 {gaps['-11']}  shares "
              + " ".join(f"{c} {report[name]['share'][c]:.2f}" for c in CLASSES if report[name]['share'][c] is not None),
              flush=True)
    # Saved before pystk2.clean(), which can segfault at exit after a run (seen 2026-11-24).
    (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    if rows:
        Image.fromarray(np.concatenate(rows, 0)).save(args.out / "overlays.png")
    ok = all(r["camera_none"] == 0 for r in report.values())
    print("camera filled on every frame" if ok else "camera still None on some frames: the patch did not take",
          flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
