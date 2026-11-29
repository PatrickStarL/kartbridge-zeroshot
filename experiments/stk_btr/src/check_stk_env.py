"""Sanity checks for stk_env before spending GPU time.

1. AI driver plays a full race: reward accounting must be 29 checkpoints + finish bonus (35 solo).
2. Random policy: episode must end via the no-progress timeout (-1) or finish, never hang.
3. Saves observation strips (gray and depth_gt) to look at.
4. Vector env throughput and per-worker memory.
"""
import argparse
import os
import time

import cv2
import numpy as np
import psutil

from stk_env import STKRaceEnv, STKVecEnv, N_ACTIONS


def save_strip(frames, path):
    # frames: list of (4, H, W) stacks -> rows of stacks
    rows = [np.concatenate(list(f), axis=1) for f in frames]
    cv2.imwrite(path, np.concatenate(rows, axis=0))


def run_single(args, ai, obs, policy, max_steps):
    env = STKRaceEnv(track=args.track, laps=args.laps, obs=obs, ai_driver=ai, seed=0)
    s = env.reset()
    assert s.shape == (4, 75, 140) and s.dtype == np.uint8, s.shape
    snaps, rewards, t0 = [s], [], time.time()
    info = {}
    for i in range(max_steps):
        s, r, d, t, info = env.step(policy())
        rewards.append(r)
        if i in (30, 150, 400):
            snaps.append(s)
        if d or t:
            break
    dt = time.time() - t0
    ep = info.get("episode")
    print(f"[{'AI' if ai else 'random'} / {obs}] steps={len(rewards)} sum_r={sum(rewards):.1f} "
          f"n(+1)={sum(1 for r in rewards if r == 1.0)} last_r={rewards[-1]} ep={ep} "
          f"({len(rewards) / dt:.0f} steps/s)", flush=True)
    return env, snaps, rewards, ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--out", default="sanity")
    ap.add_argument("--envs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. AI driver full race (gray), check reward accounting
    env, snaps, rewards, ep = run_single(args, ai=True, obs="gray", policy=lambda: 0, max_steps=20000)
    n_ck = args.laps * 10
    assert ep is not None and ep["finished"], ep
    assert sum(1 for r in rewards if r == 1.0) == n_ck - 1, "expected all but the last checkpoint as +1"
    assert rewards[-1] == (13 - ep["position"]) / 2
    save_strip(snaps, f"{args.out}/ai_gray.png")
    print(f"OK reward accounting: {n_ck - 1} checkpoints + finish {rewards[-1]}; "
          f"race time {ep['race_time']:.1f}s, {ep['steps']} steps", flush=True)

    # same process, switch to depth to look at it (env objects share the pystk2 singleton)
    env.obs_mode = "depth_gt"
    s = env.reset()
    snaps = [s]
    for i in range(160):
        s, *_ = env.step(0)
        if i in (40, 159):
            snaps.append(s)
    save_strip(snaps, f"{args.out}/ai_depth.png")

    # 2. random policy -> must terminate via stuck timeout
    env.ai_driver = False
    rng = np.random.default_rng(0)
    env.obs_mode = "gray"
    s = env.reset()
    rs, info = [], {}
    for i in range(20000):
        s, r, d, t, info = env.step(rng.integers(N_ACTIONS))
        rs.append(r)
        if d or t:
            break
    print(f"[random] steps={len(rs)} sum_r={sum(rs):.1f} ep={info.get('episode')}", flush=True)
    assert d and info["episode"]["stuck"] or info["episode"]["finished"]
    env.close()

    # 3. vector env throughput / memory
    venv = STKVecEnv(args.envs, seed=1, track=args.track, laps=args.laps, obs="gray")
    states, _ = venv.reset()
    assert states.shape == (args.envs, 4, 75, 140)
    t0, n, eps = time.time(), 300, 0
    for _ in range(n):
        states, r, d, t, infos = venv.step(rng.integers(N_ACTIONS, size=args.envs))
        eps += sum(e is not None for e in infos["episode"])
        for i in np.where(d | t)[0]:
            assert infos["final_observation"][i].any()
    dt = time.time() - t0
    rss = [psutil.Process(p.pid).memory_info().rss / 2 ** 20 for p in venv.procs]
    print(f"[vec x{args.envs}] {n * args.envs / dt:.0f} env-steps/s total, episodes ended={eps}, "
          f"worker RSS MB={np.round(rss).astype(int).tolist()}", flush=True)
    venv.close()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
