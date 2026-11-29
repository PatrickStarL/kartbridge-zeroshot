"""Step 0: speed + quality of monocular depth models on STK frames, batch of 8 (one per training env).

  python depth_bench.py --out /path/to/stk_btr/runs/depth_bench

Speed: median ms per batch of 8 on the GPU, fp16 autocast, at a few input sizes (multiples of 14).
Quality: Spearman rank correlation between model inverse depth and STK's exact inverse depth (1 - z-buffer),
per frame at the agent's 140x75 resolution. Rank correlation ignores the unknown scale/shift of relative depth.
Runs alongside training, so times include GPU contention (that is the real setting for Step B).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TP = HERE.parent / "third_party"
sys.path[:0] = [str(HERE), str(TP / "Depth-Anything-V2"), str(TP / "Video-Depth-Anything"), str(TP / "Depth-Anything-3" / "src")]

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def collect(n, track, seed=0):
    from stk_env import STKRaceEnv
    env = STKRaceEnv(track=track, obs="depth_gt", ai_driver=True, seed=seed)
    env.reset()
    rgbs, gts = [], []
    for i in range(n * 6):
        env.step(0)
        if i % 6 == 0:
            rd = env.race.render_data[0]
            rgbs.append(np.asarray(rd.image).copy())
            gts.append(1.0 - np.asarray(rd.depth, np.float32))   # inverse-depth-like, near = high
    return np.stack(rgbs), np.stack(gts)


def spearman(a, b):
    ra = np.argsort(np.argsort(a.ravel())).astype(np.float64)
    rb = np.argsort(np.argsort(b.ravel())).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    import torch
    import torch.nn.functional as F
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--track", default="lighthouse")
    ap.add_argument("--iters", type=int, default=60)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cache = out / f"frames_{args.track}.npz"
    if cache.exists():
        z = np.load(cache); rgbs, gts = z["rgb"], z["gt"]
    else:
        rgbs, gts = collect(args.frames, args.track)
        np.savez_compressed(cache, rgb=rgbs, gt=gts)
    print(f"frames {rgbs.shape} gt {gts.shape}", flush=True)
    dev = torch.device("cuda")

    # ---------- models: each maps a (B,3,H,W) ImageNet-normalized batch -> (B,H,W) inverse depth (near = high)
    models = {}

    from depth_anything_v2.dpt import DepthAnythingV2
    m = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    m.load_state_dict(torch.load(os.path.expanduser(
        "~/.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Small/snapshots/03876f8651c73a60fe4c2c48294e09fcb6838fcf/depth_anything_v2_vits.pth"), map_location="cpu"))
    m = m.to(dev).eval()
    models["DA-V2-Small"] = lambda x, m=m: m(x)                      # disparity already

    # build the bare network (the api wrapper pulls in export deps we do not need)
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from omegaconf import OmegaConf
    from depth_anything_3.cfg import create_object
    snap = Path(snapshot_download("depth-anything/DA3-SMALL"))
    net3 = create_object(OmegaConf.create(json.loads((snap / "config.json").read_text())["config"]))
    sd = load_file(str(snap / "model.safetensors"))
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    missing, unexpected = net3.load_state_dict(sd, strict=False)
    print(f"DA3 weights: missing {len(missing)} unexpected {len(unexpected)}", flush=True)
    class _W: pass
    m3 = _W(); m3.model = net3.to(dev).eval()
    def da3(x, m3=m3):
        o = m3.model(x[:, None], None, None, [], False, False, "first")   # each env = its own single view
        d = o["depth"] if isinstance(o, dict) else o.depth
        return 1.0 / d.reshape(x.shape[0], *x.shape[-2:]).clamp_min(1e-3)
    models["DA3-Small"] = da3

    from video_depth_anything.video_depth_stream import VideoDepthAnything
    mv = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    mv.load_state_dict(torch.load(os.path.expanduser(
        "~/.cache/huggingface/hub/models--depth-anything--Video-Depth-Anything-Small/snapshots/256875362cff76724b920335dfb4b29dd611f66e/video_depth_anything_vits.pth"), map_location="cpu"), strict=True)
    mv = mv.to(dev).eval()
    vcache = {}
    def vda(x, mv=mv):
        # streaming: each env keeps its own temporal cache; here all 8 envs go in one batch with a batched cache.
        # Cost-wise this is one image-encoder pass + the temporal head reading cached hidden states.
        feats = mv.forward_features(x[:, None])
        key = tuple(x.shape)
        d, c = mv.forward_depth(feats, (x.shape[0], 1, *x.shape[1:]), cached_hidden_state_list=vcache.get(key))
        vcache[key] = c
        return d[:, 0]
    models["VideoDA-Small (stream)"] = vda

    sizes = [(140, 266), (196, 364), (266, 504)]   # (H, W), multiples of 14; render is 150x280
    res = []
    vis_rows = {}
    for name, fn in models.items():
        for (H, W) in sizes:
            def prep(idx):
                b = np.stack([cv2.resize(rgbs[i], (W, H), interpolation=cv2.INTER_AREA if W < 280 else cv2.INTER_CUBIC) for i in idx])
                b = (b.astype(np.float32) / 255.0 - MEAN) / STD
                return torch.from_numpy(b).permute(0, 3, 1, 2).contiguous().to(dev)
            vcache.clear()
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    for k in range(5):
                        fn(prep(range(8)))
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    ts = []
                    for k in range(args.iters):
                        idx = [(k * 8 + j) % len(rgbs) for j in range(8)]
                        x = prep(idx)
                        torch.cuda.synchronize(); t0 = time.perf_counter()
                        y = fn(x)
                        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
                    mem = torch.cuda.max_memory_allocated() / 2**20
                    # quality over all frames, in order (matters for the streaming model)
                    vcache.clear()
                    rhos, preds = [], []
                    for s in range(0, len(rgbs), 8):
                        idx = list(range(s, min(s + 8, len(rgbs))))
                        y = fn(prep(idx)).float()
                        y = F.interpolate(y[:, None], size=(75, 140), mode="area")[:, 0].cpu().numpy()
                        for j, i in enumerate(idx):
                            g = cv2.resize(gts[i], (140, 75), interpolation=cv2.INTER_AREA)
                            rhos.append(spearman(y[j], g)); preds.append(y[j])
            except Exception as e:  # report and keep going
                print(f"{name} {H}x{W}: FAILED {type(e).__name__}: {e}", flush=True)
                continue
            r = dict(model=name, h=H, w=W, ms_per_batch8=round(float(np.median(ts)), 2), p90_ms=round(float(np.percentile(ts, 90)), 2),
                     frames_per_s=round(8000 / float(np.median(ts)), 0), peak_mem_mb=round(mem), spearman=round(float(np.mean(rhos)), 3))
            res.append(r)
            print(json.dumps(r), flush=True)
            if (H, W) == (140, 266):
                vis_rows[name] = preds
    (out / "results.json").write_text(json.dumps(res, indent=1))

    # visual: rows = 4 sample frames; cols = RGB | exact | each model (per-frame min-max)
    def norm(a):
        a = a.astype(np.float32); lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    rows = []
    for i in np.linspace(0, len(rgbs) - 1, 4).astype(int):
        cols = [cv2.cvtColor(cv2.resize(rgbs[i], (140, 75), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR),
                cv2.cvtColor(norm(cv2.resize(gts[i], (140, 75), interpolation=cv2.INTER_AREA)), cv2.COLOR_GRAY2BGR)]
        cols += [cv2.cvtColor(norm(vis_rows[n][i]), cv2.COLOR_GRAY2BGR) for n in models if n in vis_rows]
        rows.append(np.concatenate(cols, 1))
    img = cv2.resize(np.concatenate(rows, 0), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "compare_140x266.png"), img)
    print("columns: RGB | exact STK depth | " + " | ".join(n for n in models if n in vis_rows), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
