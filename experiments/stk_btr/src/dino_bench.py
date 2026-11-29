"""Step 0 for depth_da_dino: DINOv2-S/14 (registers) speed, PCA fit, and a cross-track feature check.

  python dino_bench.py --out /path/to/stk_btr/runs/dino_bench

1. Frames: built-in AI drives each track; every 6th frame kept (RGB at 266x140, the size the agent pipeline uses).
2. Speed: ms per batch of 8 for DA-V2-S alone vs DA-V2-S + DINOv2-S (fp16), i.e. the extra cost per training step.
3. PCA: 384 -> 16 dims fit on patch tokens of the TRAINING tracks only -> kartbridge/dino_pca.npz (mean, components,
   scale = 3 sigma per component). Held-out tracks never touch the fit.
4. Feature check: k-means (k=8) on training-track PCA features; every track's frames are coloured by nearest cluster.
   If road / walls / sky / off-road get the same colours on held-out tracks, the features carry across tracks.
   Numbers: explained variance; per-track mean distance to the nearest cluster centre (held-out vs training).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _collect(track, n, path):
    from stk_env import STKRaceEnv
    env = STKRaceEnv(track=track, obs="rgb_da", ai_driver=True, seed=7)
    env.reset()
    out = []
    for i in range(n * 6):
        o, r, d, t, _ = env.step(0)
        if i % 6 == 0:
            out.append(o[0].copy())
        if d or t:
            env.reset()
    # save to disk: os._exit right after a Queue.put can kill the feeder thread before the data is sent
    np.save(path, np.stack(out))
    os._exit(0)


def collect(tracks, n, cache):
    if cache.exists():
        z = np.load(cache)
        if all(t in z for t in tracks):
            return {t: z[t] for t in tracks}
    ctx = mp.get_context("spawn")
    paths = {t: cache.parent / f"frames_{t}.npy" for t in tracks}
    ps = [ctx.Process(target=_collect, args=(t, n, str(paths[t]))) for t in tracks]
    [p.start() for p in ps]
    [p.join(1800) for p in ps]
    missing = [t for t in tracks if not paths[t].exists()]
    assert not missing, f"frame collection failed for {missing}"
    res = {t: np.load(paths[t]) for t in tracks}
    np.savez_compressed(cache, **res)
    return res


def main():
    import torch
    from depth_da import DepthEstimator, load_dino, DINO_PCA, DINO_K
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="lighthouse,zengarden,hacienda,scotland")
    ap.add_argument("--heldout", default="snowmountain,olivermath")
    ap.add_argument("--frames", type=int, default=64)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    train, held = args.train.split(","), args.heldout.split(",")
    frames = collect(train + held, args.frames, out / "frames.npz")
    print({t: f.shape for t, f in frames.items()}, flush=True)

    dev = torch.device("cuda")
    est = DepthEstimator(dev)
    dino = load_dino(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def prep(b):
        x = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float().div_(255)
        return (x - mean) / std

    @torch.no_grad()
    def tokens(b):
        with torch.autocast("cuda", dtype=torch.float16):
            return dino.forward_features(prep(b))["x_norm_patchtokens"].float()

    # ---- speed (batch of 8, the per-step batch in training)
    b8 = frames[train[0]][:8]
    def timeit(fn, n=60):
        for _ in range(5): fn()
        torch.cuda.synchronize(); ts = []
        for _ in range(n):
            t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts))
    ms_da = timeit(lambda: est(b8))
    ms_dino = timeit(lambda: tokens(b8))
    print(f"speed (batch 8): DA {ms_da:.1f} ms, DINO {ms_dino:.1f} ms, DA+DINO {ms_da + ms_dino:.1f} ms", flush=True)

    # ---- tokens for all frames
    tok = {}
    for t, f in frames.items():
        tok[t] = torch.cat([tokens(f[i:i + 16]) for i in range(0, len(f), 16)]).cpu().numpy()   # (N, 190, 384)
    G = frames[train[0]].shape[1] // 14, frames[train[0]].shape[2] // 14

    # ---- PCA on training tracks only
    X = np.concatenate([tok[t].reshape(-1, 384) for t in train])
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    comp = Vt[:DINO_K]
    var = (S ** 2) / (S ** 2).sum()
    proj = (X - mu) @ comp.T
    scale = 3 * proj.std(0)
    np.savez(DINO_PCA, mean=mu.astype(np.float32), components=comp.astype(np.float32), scale=scale.astype(np.float32),
             train_tracks=np.array(train))
    ev = float(var[:DINO_K].sum())
    print(f"PCA: {DINO_K} dims explain {ev:.1%} of variance (train tracks) -> {DINO_PCA}", flush=True)

    # ---- k-means on training PCA features, nearest-centre distance per track
    from numpy.random import default_rng
    rng = default_rng(0)
    P = proj / scale
    C = P[rng.choice(len(P), 8, replace=False)]
    for _ in range(50):
        lab = ((P[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([P[lab == k].mean(0) if (lab == k).any() else C[k] for k in range(8)])
    stats = {}
    pal = (np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                     [70, 240, 240], [240, 50, 230]], np.uint8))[:, ::-1]
    rows = []
    for t in train + held:
        p = ((tok[t].reshape(-1, 384) - mu) @ comp.T) / scale
        dist = np.sqrt(((p[:, None] - C[None]) ** 2).sum(-1))
        stats[t] = dict(split="train" if t in train else "heldout", nearest_centre_dist=round(float(dist.min(1).mean()), 3),
                        within_3sigma=round(float((np.abs(p) <= 1).all(1).mean()), 3))
        lab = dist.argmin(1).reshape(len(frames[t]), *G)
        for i in (8, 40):
            rgb = cv2.cvtColor(frames[t][i], cv2.COLOR_RGB2BGR)
            seg = cv2.resize(pal[lab[i]], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            row = np.concatenate([rgb, cv2.addWeighted(rgb, 0.35, seg, 0.65, 0)], 1)
            cv2.putText(row, f"{t} ({stats[t]['split']})", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            rows.append(row)
    cv2.imwrite(str(out / "dino_clusters.png"), np.concatenate(rows, 0))
    res = dict(ms_batch8=dict(da=round(ms_da, 1), dino=round(ms_dino, 1)), pca_dims=DINO_K, explained_var=round(ev, 3),
               tracks=stats)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    os._exit(0)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
