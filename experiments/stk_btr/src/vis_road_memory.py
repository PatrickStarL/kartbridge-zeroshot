"""Video: the road-memory fix. A scripted driver follows the track and swerves onto the grass every few seconds.

  SUPERTUXKART_ASSETS_DIR=/path/to/proc_tracks2 GALLIUM_DRIVER=d3d12 \
  python vis_road_memory.py --track proc_0340 --out /path/to/stk_btr/runs/road_memory_vis

Panels: game view | mask WITHOUT memory (seeded only from around the kart, as before the fix) | mask WITH road memory.
Top bar: green = the game says the kart is on the road, red = off the road; the text gives both masks' verdicts.
Driver: pure pursuit on the track's driveline (15 m look-ahead); every SWERVE_EVERY s the target is moved
SWERVE_OFF m to one side of the road for SWERVE_LEN s, then back.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FF = "/path/to/conda/envs/kart/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
SWERVE_EVERY, SWERVE_LEN, LOOK = 7.0, 2.5, 15.0


def target_steer(env, offset, sign):
    ti, k = env.track_info, env._kart()
    nodes, pdist, L = np.asarray(ti.path_nodes), np.asarray(ti.path_distance), ti.length
    d = (k.distance_down_track + LOOK) % L
    j = int(np.searchsorted(pdist[:, 0], d, side="right") - 1) % len(nodes)
    a, b = nodes[j, 0], nodes[j, 1]
    seg = b - a
    t = np.clip((d - pdist[j, 0]) / max(1e-6, pdist[j, 1] - pdist[j, 0]), 0, 1)
    p = a + t * seg
    lat = np.array([seg[2], 0.0, -seg[0]]); lat /= np.linalg.norm(lat) + 1e-9
    p = p + offset * lat
    loc, front = np.asarray(k.location), np.asarray(k.front)
    h = front - loc; v = p - loc
    cross = h[0] * v[2] - h[2] * v[0]
    ang = np.arctan2(cross, h[0] * v[0] + h[2] * v[2])
    return float(np.clip(sign * 2.0 * ang, -1, 1))


def action_for(steer):
    from stk_env import STEER_VALUES
    i = int(np.argmin([abs(steer - s) for s in STEER_VALUES]))
    return i * 4      # no drift, no item


def panel(m, title, verdict):
    img = cv2.cvtColor(cv2.resize(m, (266, 140), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB)
    for txt, y in ((title, 14), (verdict, 30)):
        cv2.putText(img, txt, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(img, txt, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 0), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--sign", type=float, default=-1.0)
    ap.add_argument("--swerve", type=int, default=1, help="0: follow the road only (real tracks have walls)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from stk_env import STKRaceEnv
    from road_mask_env import RoadMasker, mask_on_road
    env = STKRaceEnv(track=a.track, obs="rgb_da", laps=3, seed=1, no_progress_s=60, max_episode_s=a.seconds + 10)
    masker = RoadMasker(threads=2, n_streams=2)
    rgb = env.reset()
    masker.reset_memory(0)
    path = out / f"road_memory_{a.track}.mp4"
    W, H = 266 * 3, 140 + 16
    ff = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W * 2}x{H * 2}",
                           "-r", "15", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)],
                          stdin=subprocess.PIPE)
    n = int(a.seconds * 15)
    stats = dict(game_on=0, mem_agree=0, old_agree=0, steps=0)
    side = 1
    for i in range(n):
        tsec = i / 15
        phase = tsec % SWERVE_EVERY
        if phase < 1 / 15:
            side = -side
        off = side * (env.track_info.path_width[0][0] / 2 + 7) if a.swerve and 3.0 <= phase < 3.0 + SWERVE_LEN else 0.0
        steer = target_steer(env, off, a.sign)
        rgb, r, d, t, info = env.step(action_for(steer))
        masker.reset_memory(1)                        # stream 1: no memory = the old behaviour, every frame
        m, _ = masker(np.concatenate([rgb, rgb]), streams=[0, 1])
        new, old = m[0], m[1]
        on = info["on_road"]
        vn, vo = mask_on_road(new), mask_on_road(old)
        stats["steps"] += 1; stats["game_on"] += on; stats["mem_agree"] += vn == on; stats["old_agree"] += vo == on
        bar = np.zeros((16, W, 3), np.uint8); bar[:] = (40, 170, 60) if on else (200, 40, 40)
        cv2.putText(bar, f"game: {'ON the road' if on else 'OFF the road'}   t={tsec:5.1f}s", (6, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        view = rgb[0].copy()
        cv2.putText(view, "game view", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(view, "game view", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 0), 1)
        row = np.concatenate([view, panel(old, "old: no memory", f"says {'ON' if vo else 'OFF'} road"),
                              panel(new, "new: road memory", f"says {'ON' if vn else 'OFF'} road")], 1)
        frame = cv2.resize(np.concatenate([bar, row], 0), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
        ff.stdin.write(np.ascontiguousarray(frame).tobytes())
        if d or t:
            break
    ff.stdin.close(); ff.wait()
    s = stats["steps"]
    print(f"{a.track}: {s} steps, game on-road {stats['game_on'] / s:.2f}, agreement with game: "
          f"old {stats['old_agree'] / s:.3f}, new {stats['mem_agree'] / s:.3f} -> {path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
