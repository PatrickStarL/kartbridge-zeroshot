"""Random policy for many episodes: how often does distance_down_track jump, and does any episode still earn
checkpoints it did not drive? (Old bug: 12/966 random episodes got +8..+9 in ~20 s.)"""
import multiprocessing as mp
import sys
import time
import numpy as np
from stk_env import STKVecEnv, N_ACTIONS

if __name__ == "__main__":
    mp.set_start_method("spawn")
    n_eps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    envs = 8
    venv = STKVecEnv(envs, seed=7, track="lighthouse", laps=3, obs="gray")
    venv.reset()
    rng = np.random.default_rng(0)
    eps, t0 = [], time.time()
    while len(eps) < n_eps:
        _, _, _, _, info = venv.step(rng.integers(N_ACTIONS, size=envs))
        eps += [e for e in info["episode"] if e is not None]
    venv.close()
    ck = np.array([e["ckpts"] for e in eps]); comp = np.array([e["completion"] for e in eps])
    jumps = np.array([e["jumps"] for e in eps]); secs = np.array([e["race_time"] for e in eps])
    rate = ck / np.maximum(secs, 1e-6)
    print(f"{len(eps)} episodes in {time.time() - t0:.0f}s")
    print(f"episodes with >=1 jump: {(jumps > 0).sum()}  (total jumps {jumps.sum()})")
    print(f"checkpoints histogram: {dict(zip(*np.unique(ck, return_counts=True)))}")
    print(f"max checkpoints/second: {rate.max():.2f} (AI driver: 30 ckpts / 104 s = 0.29)")
    print(f"ckpts vs completion consistent: {np.all(ck <= np.floor(np.maximum(comp, 0) * 10 + 1e-9) + 1)}")
