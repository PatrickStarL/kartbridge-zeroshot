"""Frames + exact road masks on generated tracks (pv3), for the road detector of mask v11.

Pass "drive" (normal track): a scripted driver (pure pursuit on the driveline with a wandering lateral offset and a
swerve off the road every ~7 s) drives with player control; every action and the game's on-road flag are saved, and
every 3rd frame (266x140, as the policy's camera) and the kart's location.
Pass "seg" (the road-segmentation copy made by seg_track.py, SUPERTUXKART_ASSETS_DIR=<pv3_seg>): the same actions are
replayed - player-control replays are exactly deterministic, so the kart drives the same path - and the magenta road
pixels of the same frames give the exact road mask (incl. far road, hidden behind trees where they hide it).
The seg copy keeps STK's material physics (seg_track.py), and the seg pass checks the kart's location against the
drive pass ("dloc", metres per saved frame); build_pv3_tokens.py uses only frames before any drift.

  SUPERTUXKART_ASSETS_DIR=<pv3_tracks> python collect_pv3.py --pass drive --track pv3_00042 --out <dir>
  SUPERTUXKART_ASSETS_DIR=<pv3_seg>    python collect_pv3.py --pass seg   --track pv3_00042 --out <dir>
"""
import argparse, os, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EVERY = 3


def road_from_seg(img):
    """raw seg render (H, W, 3) -> road (140, 266) bool: magenta = road"""
    m = ((img[..., 0] > 120) & (img[..., 2] > 120) & (img[..., 1] < 0.5 * np.minimum(img[..., 0], img[..., 2]))).astype(np.float32)
    return cv2.resize(m, (266, 140), interpolation=cv2.INTER_AREA) >= 0.5


RESCUE = 255


def do_step(env, act):
    """act RESCUE: ask the game to rescue the kart (stuck in scenery), else a normal env action"""
    if act == RESCUE:
        p = env.pystk2
        env.race.step(p.Action(steer=0.0, acceleration=0.0, brake=False, drift=False, fire=False, nitro=False, rescue=True))
        env.state.update()
        return env._frame()[None], {"on_road": bool(env._kart().is_on_road)}
    rgb, r, d, t, info = env.step(act)
    return rgb, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="mode", choices=["drive", "seg"], required=True)
    ap.add_argument("--track", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=60)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from stk_env import STKRaceEnv
    import vis_road_memory as vr
    seed = int(a.track.split("_")[-1]) if a.track.split("_")[-1].isdigit() else 0
    env = STKRaceEnv(track=a.track, obs="rgb_da", laps=3, seed=seed, ai_driver=False, no_progress_s=1e6,
                     max_episode_s=a.seconds + 10)
    env.reset()
    n = int(a.seconds * 15)
    if a.mode == "drive":
        rng = np.random.default_rng(seed)
        acts, flags, rgbs, locs = [], [], [], []
        side, off, w = 1, 0.0, float(env.track_info.path_width[0][0])
        depth = rng.uniform(2, 5)
        dist = []
        for i in range(n):
            ts = i / 15; phase = ts % vr.SWERVE_EVERY
            if phase < 1 / 15:
                side = -side
            off = float(np.clip(off + rng.normal(0, 0.15), -0.35 * w, 0.35 * w))     # wander inside the road
            if phase < 1 / 15:
                depth = rng.uniform(2, 5)                    # metres beyond the road edge
            o = side * (w / 2 + depth) if 3.0 <= phase < 3.0 + vr.SWERVE_LEN else off
            act = vr.action_for(vr.target_steer(env, o, -1.0) + rng.normal(0, 0.15))
            dist.append(env._kart().overall_distance)
            if len(dist) > 45 and dist[-1] - dist[-45] < 3:   # stuck for 3 s: rescue
                act, dist = RESCUE, []
            rgb, info = do_step(env, act)
            acts.append(act); flags.append(bool(info["on_road"]))
            if i % EVERY == EVERY - 1:
                rgbs.append(rgb[0].copy()); locs.append(np.array(env._kart().location))
        np.savez_compressed(out / f"{a.track}_drive.npz", rgb=np.stack(rgbs), actions=np.array(acts, np.uint8),
                            on_road=np.array(flags), loc=np.array(locs, np.float32))
        print(a.track, "drive", len(acts), "steps, on-road %.2f" % np.mean(flags), flush=True)
    else:
        acts = np.load(out / f"{a.track}_drive.npz")["actions"]
        roads, locs = [], []
        for i, act in enumerate(acts):
            do_step(env, int(act))
            if i % EVERY == EVERY - 1:
                roads.append(road_from_seg(np.asarray(env.race.render_data[0].image))); locs.append(np.array(env._kart().location))
        dloc = np.linalg.norm(np.array(locs) - np.load(out / f"{a.track}_drive.npz")["loc"][:len(locs)], axis=1)
        np.savez_compressed(out / f"{a.track}_seg.npz", road=np.packbits(np.stack(roads), axis=-1), dloc=dloc.astype(np.float32))
        print(a.track, "seg", len(roads), "frames, road share %.2f, max drift %.3f m" % (np.mean(roads), dloc.max()), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
