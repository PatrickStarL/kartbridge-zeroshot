"""Labelled frames in STK 1.5 (pystk2 0.7.4) in qilin's road_data format, plus geometric segmentation masks.

Run on the cloud machine from qilin's checkout, with the camera-patched pystk2 of cloud/setup_instance.sh:
    cd ~/kb/qilin && uv run --no-sync python ~/kb/scripts/seg_collect_stk15.py --tracks lighthouse hacienda \
        --steps 800 --output runs/data/seg_frames
    ... --tracks-from configs/btr_geometry_teacher.yaml          # his 253 training tracks
    ... --scatter --steps 200 --output runs/data/seg_frames_scattered

What it adds to stk_algo.road_data: every row also gets `seg`, (N, 3, H, W) uint8, the share of each pixel that is
track, kart and sky (the layout of the old-game data, E:/kartbridge_cache/data/seg_road). Everything else (frames,
depth, points, episodes, poses, the collectors, the seeds per track) is his code, called unchanged: SourceEnv is
subclassed only so that depth_frame(), which each of his collectors calls once per recorded row, also labels that
row's render.

Labels (scripts/seg_geom_labels.geometric), from the 320x180 render: sky where the depth buffer is at the far plane;
kart inside an oriented box around a kart; track where the unprojected pixel lies within half the road width of the
nearest centerline segment; the rest background. Pooled by area to the frame size. Checked on the six held-out tracks
by scripts/cloud_camera_check.py (2026-11-24): own kart projects onto itself in 66/66 frames, the pixel below it
unprojects to 0.73 m from it. Only centerline segments within SEGMENT_RADIUS_M of the kart are searched (speed);
road further away is labelled background.

Resume and crashes: a finished track is written atomically and skipped on restart. A track is marked
<track>.started before collection and the mark removed after; a mark without a finished file means that track
crashed the simulator before, so it is skipped and listed in failed.txt (run the command again to go on).
"""
import argparse
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg_geom_labels import geometric  # noqa: E402
from seg_label_check import project, segments  # noqa: E402

SEGMENT_RADIUS_M = 250.
BUILTIN_UNSEEN = ["lighthouse", "hacienda", "zengarden", "snowtuxpeak", "scotland", "abyss"]


def labelling_env(base):
    class LabellingEnv(base):
        """SourceEnv whose depth_frame() also stores the geometric masks of the current render in self.seg_rows."""

        seg_rows, kart_hits = [], 0
        _segs_for = None

        def depth_frame(self):
            frame = super().depth_frame()
            if self._segs_for != self.track_name:
                self._segs = segments(self.track)
                self._segs_for = self.track_name
            cam = self.world.players[0].camera
            if cam is None:
                raise RuntimeError("players[0].camera is None: the camera-patched pystk2 is not installed")
            depth = np.asarray(self.race.render_data[0].depth, dtype=np.float32)
            view, proj = np.array(cam.view, dtype=np.float64), np.array(cam.projection, dtype=np.float64)
            kart = np.asarray(self.world.karts[0].location, dtype=np.float64)
            starts, ends, widths = self._segs
            near = np.minimum(np.linalg.norm((starts - kart)[:, [0, 2]], axis=1),
                              np.linalg.norm((ends - kart)[:, [0, 2]], axis=1)) < SEGMENT_RADIUS_M
            if not near.any():
                near[:] = True
            cls = geometric(depth, view, proj, (starts[near], ends[near], widths[near]), self.world.karts)
            size = (self.config["width"], self.config["height"])
            self.seg_rows.append(np.stack([
                (cv2.resize((cls == c).astype(np.float32), size, interpolation=cv2.INTER_AREA) * 255).round()
                .astype(np.uint8) for c in (1, 2, 3)]))
            px, py = project(kart, view, proj, depth.shape)
            h, w = depth.shape
            self.kart_hits += int(0 <= py < h and 0 <= px < w and (cls[max(py - 3, 0):py + 4, max(px - 3, 0):px + 4] == 2).any())
            return frame
    return LabellingEnv


def track_list(args):
    tracks = list(args.tracks or [])
    if args.tracks_from:
        import yaml
        tracks += yaml.safe_load(args.tracks_from.read_text())["source"]["train_tracks"]
    if args.unseen:
        import json
        held = json.loads(Path("configs/heldout_addons.json").read_text())["heldout_addons"]
        tracks += BUILTIN_UNSEEN + held
    return list(dict.fromkeys(tracks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", nargs="*")
    parser.add_argument("--tracks-from", type=Path, help="a config whose source.train_tracks are added")
    parser.add_argument("--unseen", action="store_true", help="add the 30 unseen tracks (6 built-in + 24 held out)")
    parser.add_argument("--steps", type=int, default=800, help="labelled frames per track")
    parser.add_argument("--seed", type=int, default=831)
    parser.add_argument("--output", type=Path, default=Path("runs/data/seg_frames"))
    parser.add_argument("--asset-root", type=Path, help="game data folder; default: the config's")
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--scatter", action="store_true", help="road_data.collect_scattered instead of collect")
    args = parser.parse_args()

    from stk_algo.road_data import collect, collect_scattered
    from stk_algo.runtime import load_config
    from stk_algo.source import SourceEnv

    config = load_config(device="cpu")
    if args.asset_root is not None:
        config["source"]["asset_root"] = str(args.asset_root.resolve())
    if args.width is not None:
        config["source"]["width"], config["source"]["height"] = args.width, args.height
    tracks = track_list(args)
    args.output.mkdir(parents=True, exist_ok=True)
    failed_file = args.output / "failed.txt"
    failed = set(failed_file.read_text().split()) if failed_file.exists() else set()
    # His env sets overlay=False, so his frames (and these) have no minimap, timer or speedometer.
    env = labelling_env(SourceEnv)(config["source"])
    try:
        for track in tracks:
            final, mark = args.output / f"{track}.npz", args.output / f"{track}.started"
            if final.exists() or track in failed:
                continue
            if mark.exists():
                failed.add(track)
                failed_file.write_text("\n".join(sorted(failed)) + "\n")
                print(f"{track}: crashed the simulator before, skipped", flush=True)
                continue
            mark.touch()
            t0 = time.time()
            env.seg_rows, env.kart_hits = [], 0
            rng = np.random.default_rng([args.seed, zlib.crc32(track.encode())])
            try:
                data = (collect_scattered if args.scatter else collect)(env, config, track, args.steps, rng)
            except Exception as error:  # a track the collector refuses (no placed start, ...)
                failed.add(track)
                failed_file.write_text("\n".join(sorted(failed)) + "\n")
                mark.unlink()
                print(f"{track}: failed, {type(error).__name__}: {error}", flush=True)
                continue
            seg = np.stack(env.seg_rows[:len(data["episode"])])
            if len(seg) != len(data["episode"]):
                raise RuntimeError(f"{track}: {len(seg)} masks for {len(data['episode'])} rows")
            data["seg"] = seg
            temporary = args.output / f"{track}.npz.tmp"
            with open(temporary, "wb") as file:
                np.savez(file, **data)
                file.flush()
                os.fsync(file.fileno())
            temporary.rename(final)
            mark.unlink()
            n = len(seg)
            print(f"{track}: {n} frames, {int(data['episode'].max()) + 1} episodes, {data['on_road'].mean():.0%} on road, "
                  f"track share {seg[:, 0].mean() / 255:.2f}, kart {seg[:, 1].mean() / 255:.3f}, "
                  f"sky {seg[:, 2].mean() / 255:.2f}, own kart in its mask {env.kart_hits}/{n}, "
                  f"{time.time() - t0:.0f} s", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
