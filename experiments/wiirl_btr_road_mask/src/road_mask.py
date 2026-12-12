"""Road mask from DINOv2 patch features with no labels and no trained network (option A).

  python road_mask.py --out ../runs/road_mask

Idea: the chase camera always looks at the kart from behind, so the patches right below / around the kart are road.
  1. k-means (k clusters, cosine) on DINOv2-S/14 patch tokens of the 4 TRAINING tracks only.
  2. Per frame, "seed" = patches in a fixed box at the bottom centre of the image. Road clusters = clusters that cover
     >= SEED_FRAC of the seed box in this frame (so asphalt and dirt are both picked when the kart drives on them,
     while the kart itself, which covers few seed patches, is not).
  3. A1 (blocky): road = patches in a road cluster that are connected to the seed box (4-connectivity).
  4. A2 (smooth): cosine similarity of every patch to the mean token of the road-cluster seed patches, upsampled
     bilinearly to full resolution, thresholded halfway between the road and non-road mean similarity of A1.
Both are run at the training input size (266x140 -> 10x19 patches) and at 2x (532x280 -> 20x38 patches).
Seed boxes are per game (SEED). Outputs: <out>/<track>.png (rows = frames; columns = RGB | A1 1x | A2 1x | A1 2x | A2 2x), mkw.png, timing.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from depth_da import load_dino  # noqa: E402

TRAIN = ["lighthouse", "zengarden", "hacienda", "scotland"]
HELD = ["snowmountain", "olivermath"]
FRAMES = HERE.parent / "runs" / "dino_bench"
MKW = Path(os.environ.get("MKW_FRAMES", "mkw_frames"))  # Mario Kart Wii frames of your own; none are in this repository
K, SEED_FRAC = 8, 0.25
# seed box per game (fractions of image height/width): STK = just below the kart; MKW = just ahead of the kart
# (in MKW the kart itself fills the bottom centre)
SEED = {"stk": (0.72, 1.0, 0.40, 0.60), "mkw": (0.42, 0.58, 0.38, 0.62)}
GAME = "stk"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def seed_box(gh, gw):
    """patches in the game's seed box (fractions in SEED[GAME])"""
    y0, y1, x0, x1 = SEED[GAME]
    m = np.zeros((gh, gw), bool)
    m[int(gh * y0):max(int(gh * y0) + 1, int(round(gh * y1))), int(gw * x0):max(int(gw * x0) + 1, int(round(gw * x1)))] = True
    return m


@torch.no_grad()
def tokens(dino, imgs, scale, dev):
    """imgs uint8 (N, 140, 266, 3) -> L2-normalised tokens (N, gh, gw, 384)"""
    out = []
    for i in range(0, len(imgs), 16):
        b = imgs[i:i + 16]
        if scale != 1:
            sz = (int(round(b.shape[2] * scale / 14)) * 14, int(round(b.shape[1] * scale / 14)) * 14)   # multiple of 14
            b = np.stack([cv2.resize(x, sz, interpolation=cv2.INTER_CUBIC) for x in b])
        x = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float().div(255)
        x = (x - MEAN.to(dev)) / STD.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            t = dino.forward_features(x)["x_norm_patchtokens"].float()
        gh, gw = x.shape[2] // 14, x.shape[3] // 14
        out.append(F.normalize(t, dim=-1).view(len(b), gh, gw, -1).cpu())
    return torch.cat(out).numpy()


def kmeans(X, k, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = (X @ C.T).argmax(1)
        C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        C /= np.linalg.norm(C, axis=1, keepdims=True)
    return C


def connected_to(mask, seed):
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    keep = np.unique(lab[seed & mask])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def masks(tok, C, H, W):
    """tok (gh, gw, D) -> A1 bool (gh, gw), A2 bool (H, W)"""
    gh, gw, _ = tok.shape
    lab = (tok.reshape(-1, tok.shape[-1]) @ C.T).argmax(1).reshape(gh, gw)
    sb = seed_box(gh, gw)
    cnt = np.bincount(lab[sb], minlength=len(C)) / sb.sum()
    road_c = np.flatnonzero(cnt >= SEED_FRAC)
    if len(road_c) == 0:
        road_c = [cnt.argmax()]
    a1 = connected_to(np.isin(lab, road_c), sb)
    ref = tok[sb & np.isin(lab, road_c)].mean(0)
    sim = tok @ (ref / np.linalg.norm(ref))
    thr = 0.5 * (sim[a1].mean() + sim[~a1].mean()) if (~a1).any() else sim.min()
    simu = cv2.resize(sim.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    sbu = cv2.resize(sb.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    a2 = connected_to(simu >= thr, sbu)
    return a1, a2


def overlay(rgb, m):
    H, W = rgb.shape[:2]
    if m.shape != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    o = rgb.copy()
    o[m] = (0.45 * o[m] + 0.55 * np.array([40, 220, 90])).astype(np.uint8)
    edge = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    o[edge] = (255, 255, 255)
    return o


def label(img, txt):
    cv2.putText(img, txt, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
    cv2.putText(img, txt, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return img


def sheet(imgs, toks1, toks2, C1, C2, title):
    rows = []
    for i, rgb in enumerate(imgs):
        H, W = rgb.shape[:2]
        a1, a2 = masks(toks1[i], C1, H, W)
        b1, b2 = masks(toks2[i], C2, H, W)
        cols = [label(rgb.copy(), title if i == 0 else ""), label(overlay(rgb, a1), "A1 blocky 10x19" if i == 0 else ""),
                label(overlay(rgb, a2), "A2 smooth 10x19" if i == 0 else ""),
                label(overlay(rgb, b1), "A1 blocky 20x38" if i == 0 else ""),
                label(overlay(rgb, b2), "A2 smooth 20x38" if i == 0 else "")]
        rows.append(np.concatenate([np.pad(c, ((2, 2), (2, 2), (0, 0))) for c in cols], 1))
    return cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR)


def load_mkw():
    out = []
    for p in sorted(MKW.glob("*_rgb.png")):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        # these are figure panels: take the RGB sub-image = non-white bounding box of the left quarter
        left = im[:, : im.shape[1] // 4]
        nz = np.argwhere((left < 245).any(-1))
        (y0, x0), (y1, x1) = nz.min(0), nz.max(0)
        crop = left[y0 + 1:y1, x0 + 1:x1]
        out.append(cv2.resize(crop, (266, 140), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def main():
    global K, SEED_FRAC, GAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--seed_frac", type=float, default=SEED_FRAC)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    K, SEED_FRAC = args.k, args.seed_frac
    dev = torch.device("cuda")
    dino = load_dino(dev)
    frames = {t: np.load(FRAMES / f"frames_{t}.npy") for t in TRAIN + HELD}
    T1 = {t: tokens(dino, f, 1, dev) for t, f in frames.items()}
    T2 = {t: tokens(dino, f, 2, dev) for t, f in frames.items()}
    C1 = kmeans(np.concatenate([T1[t].reshape(-1, 384) for t in TRAIN]), K)
    C2 = kmeans(np.concatenate([T2[t].reshape(-1, 384) for t in TRAIN]), K)
    np.savez(out / "road_clusters.npz", C1=C1, C2=C2, k=K, seed_frac=SEED_FRAC, train=np.array(TRAIN))
    idx = np.linspace(4, 60, args.rows).astype(int)
    for t in TRAIN + HELD:
        split = "train" if t in TRAIN else "HELD-OUT"
        cv2.imwrite(str(out / f"{t}.png"), sheet(frames[t][idx], T1[t][idx], T2[t][idx], C1, C2, f"{t} ({split})"))
    GAME = "mkw"
    mk = load_mkw()[::2]
    cv2.imwrite(str(out / "mkw.png"), sheet(mk, tokens(dino, mk, 1, dev), tokens(dino, mk, 2, dev), C1, C2, "Mario Kart Wii"))
    # timing: DINO forward for a batch of 8 at both sizes (the extra per-step cost in training)
    b8 = frames[TRAIN[0]][:8]
    res = {}
    for s in (1, 2):
        for _ in range(3): tokens(dino, b8, s, dev)
        torch.cuda.synchronize(); ts = []
        for _ in range(20):
            t0 = time.perf_counter(); tokens(dino, b8, s, dev); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        res[f"dino_batch8_ms_{s}x"] = round(1e3 * float(np.median(ts)), 1)
    GAME = "stk"
    t0 = time.perf_counter()
    for i in range(64): masks(T1[TRAIN[0]][i], C1, 140, 266)
    res["mask_cpu_ms_per_frame_1x"] = round(1e3 * (time.perf_counter() - t0) / 64, 2)
    (out / "timing.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
