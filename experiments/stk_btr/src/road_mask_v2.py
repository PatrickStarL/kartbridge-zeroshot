"""Road mask v2: look AHEAD of the kart, not at the road it already drove over.

  python road_mask_v2.py --out /path/to/stk_btr/runs/road_mask_v2

Why v1 failed: in STK's chase camera the kart sits ~1 patch row below the horizon. On the 10x19 DINO grid almost all
visible road is BELOW the kart (behind it), and the road ahead is squeezed into 1-2 patch rows; v1 seeded from below
the kart and its connectivity was cut by the kart itself.

v2 changes:
  1. Ahead band: DINO runs on a horizontal band around the horizon and the kart (STK: rows 25%-75% of the image),
     upscaled 2x -> 10x38 patches on the part of the scene that matters for steering (~2x the base DINO cost,
     not 4x like a full 2x pass).
  2. Seed = patches beside and just above the kart (where the kart is now / is about to be), not below it.
  3. The kart box counts as road (it sits on road), so it no longer splits the mask in two.
  4. Similarity = max over the seed patches of the selected road clusters (several road prototypes, e.g. asphalt
     and its white lines), instead of one mean vector.
  5. Final mask = connected region of (similarity >= threshold) that touches the seed, inside the band.
Clusters (k-means, 16, cosine) are fit on band tokens of the 4 training tracks only.

Each output sheet shows per frame:
  RGB + grid (yellow = band, red = kart box, cyan = seed patches) | v1 cluster map | v1 mask |
  v2 cluster map (band; road clusters outlined) | v2 similarity heatmap | v2 mask
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import road_mask as v1  # noqa: E402
from depth_da import load_dino  # noqa: E402

# per game, as fractions of the 266x140 frame: band rows, kart box (y0, y1, x0, x1), seed boxes (list of y0,y1,x0,x1)
GAMES = {
    "stk": dict(band=(0.25, 0.75), kart=(0.48, 0.67, 0.44, 0.56),
                seed=[(0.48, 0.67, 0.34, 0.44), (0.48, 0.67, 0.56, 0.66), (0.40, 0.48, 0.42, 0.58)]),
    "mkw": dict(band=(0.30, 0.80), kart=(0.52, 1.00, 0.40, 0.60),
                seed=[(0.60, 0.80, 0.30, 0.40), (0.60, 0.80, 0.60, 0.70), (0.42, 0.52, 0.42, 0.58)]),
}
K, SEED_FRAC, UP = 16, 0.2, 2
THR_W = 0.5   # threshold = THR_W * mean(road sim) + (1 - THR_W) * mean(non-road sim)
PAL = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180],
                [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255],
                [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195], [128, 128, 0], [0, 0, 128],
                [128, 128, 128], [255, 255, 255], [0, 0, 0], [255, 215, 180], [100, 100, 255], [40, 40, 40]], np.uint8)


def band_px(g, H):
    y0, y1 = GAMES[g]["band"]
    return int(H * y0), int(H * y1)


def box_mask(gh, gw, boxes, band, H):
    """boxes in full-frame fractions -> bool (gh, gw) over the band's patch grid"""
    b0, b1 = band
    m = np.zeros((gh, gw), bool)
    for (y0, y1, x0, x1) in boxes:
        # convert full-frame y to band-relative patch rows
        r0 = (H * y0 - b0) / (b1 - b0) * gh
        r1 = (H * y1 - b0) / (b1 - b0) * gh
        m[max(0, int(np.floor(r0))):min(gh, int(np.ceil(r1))), int(np.floor(x0 * gw)):int(np.ceil(x1 * gw))] = True
    return m


@torch.no_grad()
def band_tokens(dino, imgs, g, dev):
    H = imgs.shape[1]
    y0, y1 = band_px(g, H)
    crop = np.ascontiguousarray(imgs[:, y0:y1])
    return v1.tokens(dino, crop, UP, dev)          # (N, gh, gw, 384)


def mask_v2(tok, C, g, H, W):
    gh, gw, _ = tok.shape
    band = band_px(g, H)
    lab = (tok.reshape(-1, tok.shape[-1]) @ C.T).argmax(1).reshape(gh, gw)
    kart = box_mask(gh, gw, [GAMES[g]["kart"]], band, H)
    seed = box_mask(gh, gw, GAMES[g]["seed"], band, H) & ~kart
    cnt = np.bincount(lab[seed], minlength=len(C)) / max(1, seed.sum())
    road_c = np.flatnonzero(cnt >= SEED_FRAC)
    if len(road_c) == 0:
        road_c = np.array([cnt.argmax()])
    protos = tok[seed & np.isin(lab, road_c)]                       # (P, D)
    sim = (tok.reshape(-1, tok.shape[-1]) @ protos.T).max(1).reshape(gh, gw)
    sim[kart] = sim.max()
    road_lab = np.isin(lab, road_c) | kart
    thr = THR_W * sim[road_lab].mean() + (1 - THR_W) * sim[~road_lab].mean() if (~road_lab).any() else sim.min()
    bh = band[1] - band[0]
    simu = cv2.resize(sim.astype(np.float32), (W, bh), interpolation=cv2.INTER_LINEAR)
    seedu = cv2.resize(seed.astype(np.uint8), (W, bh), interpolation=cv2.INTER_NEAREST).astype(bool)
    m = v1.connected_to(simu >= thr, seedu)
    full = np.zeros((H, W), bool)
    full[band[0]:band[1]] = m
    return dict(lab=lab, road_c=road_c, seed=seed, kart=kart, sim=sim, thr=thr, mask=full, band=band)


def draw_input(rgb, g, gh, gw, band):
    """RGB with band (yellow), seed patches (cyan), kart box (red), patch grid of the band"""
    H, W = rgb.shape[:2]
    o = rgb.copy()
    b0, b1 = band
    ph, pw = (b1 - b0) / gh, W / gw
    for r in range(gh + 1):
        y = int(b0 + r * ph); o[min(y, H - 1), :] = (o[min(y, H - 1), :] * 0.5 + 60).astype(np.uint8)
    for c in range(gw + 1):
        x = int(c * pw); o[b0:b1, min(x, W - 1)] = (o[b0:b1, min(x, W - 1)] * 0.5 + 60).astype(np.uint8)
    seed = box_mask(gh, gw, GAMES[g]["seed"], band, H) & ~box_mask(gh, gw, [GAMES[g]["kart"]], band, H)
    for r, c in np.argwhere(seed):
        cv2.rectangle(o, (int(c * pw), int(b0 + r * ph)), (int((c + 1) * pw), int(b0 + (r + 1) * ph)), (0, 255, 255), 1)
    ky0, ky1, kx0, kx1 = GAMES[g]["kart"]
    cv2.rectangle(o, (int(kx0 * W), int(ky0 * H)), (int(kx1 * W), int(ky1 * H)), (255, 40, 40), 1)
    cv2.rectangle(o, (0, b0), (W - 1, b1 - 1), (255, 220, 0), 1)
    return o


def cluster_img(lab, road_c, H, W, band=None):
    img = PAL[lab % len(PAL)]
    edge = np.zeros(lab.shape, bool)
    rc = np.isin(lab, road_c)
    if band is None:
        out = cv2.resize(img, (W, H), interpolation=cv2.INTER_NEAREST)
        rcu = cv2.resize(rc.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    else:
        out = np.full((H, W, 3), 30, np.uint8)
        bh = band[1] - band[0]
        out[band[0]:band[1]] = cv2.resize(img, (W, bh), interpolation=cv2.INTER_NEAREST)
        rcu = np.zeros((H, W), np.uint8)
        rcu[band[0]:band[1]] = cv2.resize(rc.astype(np.uint8), (W, bh), interpolation=cv2.INTER_NEAREST)
    e = cv2.morphologyEx(rcu, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    out[e] = (255, 255, 255)
    return out


def heat(sim, thr, H, W, band):
    out = np.full((H, W, 3), 30, np.uint8)
    bh = band[1] - band[0]
    s = cv2.resize(sim.astype(np.float32), (W, bh), interpolation=cv2.INTER_LINEAR)
    lo, hi = np.percentile(s, 2), s.max()
    u8 = np.clip((s - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    out[band[0]:band[1]] = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    c = cv2.morphologyEx((s >= thr).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    out[band[0]:band[1]][c] = (0, 255, 0)
    return out


def sheet(imgs, t1, t2, C1, C2, g, title):
    rows = []
    for i, rgb in enumerate(imgs):
        H, W = rgb.shape[:2]
        v1.GAME = g
        lab1 = (t1[i].reshape(-1, 384) @ C1.T).argmax(1).reshape(t1[i].shape[:2])
        sb = v1.seed_box(*lab1.shape)
        cnt = np.bincount(lab1[sb], minlength=len(C1)) / sb.sum()
        rc1 = np.flatnonzero(cnt >= v1.SEED_FRAC)
        _, a2 = v1.masks(t1[i], C1, H, W)
        r = mask_v2(t2[i], C2, g, H, W)
        gh, gw = t2[i].shape[:2]
        names = ["input: band/seed/kart", "v1 clusters", "v1 mask", "v2 clusters (band)", "v2 similarity", "v2 mask"]
        cols = [draw_input(rgb, g, gh, gw, r["band"]), cluster_img(lab1, rc1, H, W), v1.overlay(rgb, a2),
                cluster_img(r["lab"], r["road_c"], H, W, r["band"]), heat(r["sim"], r["thr"], H, W, r["band"]),
                v1.overlay(rgb, r["mask"])]
        cols = [v1.label(c, (title + " | " if (i == 0 and k == 0) else "") + names[k] if i == 0 else "")
                for k, c in enumerate(cols)]
        rows.append(np.concatenate([np.pad(c, ((2, 2), (2, 2), (0, 0))) for c in cols], 1))
    return cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR)


def main():
    global THR_W
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--tight", action="store_true", help="smaller seed boxes right next to the kart")
    ap.add_argument("--thr_w", type=float, default=0.5)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    THR_W = args.thr_w
    if args.tight:   # one patch column beside the kart, two patch rows above it
        GAMES["stk"]["seed"] = [(0.50, 0.67, 0.405, 0.44), (0.50, 0.67, 0.56, 0.595), (0.43, 0.48, 0.46, 0.54)]
        GAMES["mkw"]["seed"] = [(0.62, 0.78, 0.35, 0.40), (0.62, 0.78, 0.60, 0.65), (0.44, 0.52, 0.46, 0.54)]
    dev = torch.device("cuda")
    dino = load_dino(dev)
    frames = {t: np.load(v1.FRAMES / f"frames_{t}.npy") for t in v1.TRAIN + v1.HELD}
    T1 = {t: v1.tokens(dino, f, 1, dev) for t, f in frames.items()}
    T2 = {t: band_tokens(dino, f, "stk", dev) for t, f in frames.items()}
    C1 = v1.kmeans(np.concatenate([T1[t].reshape(-1, 384) for t in v1.TRAIN]), K)
    C2 = v1.kmeans(np.concatenate([T2[t].reshape(-1, 384) for t in v1.TRAIN]), K)
    np.savez(out / "road_clusters_v2.npz", C1=C1, C2=C2)
    idx = np.linspace(4, 60, args.rows).astype(int)
    for t in v1.TRAIN + v1.HELD:
        split = "train" if t in v1.TRAIN else "HELD-OUT"
        cv2.imwrite(str(out / f"{t}.png"), sheet(frames[t][idx], T1[t][idx], T2[t][idx], C1, C2, "stk", f"{t} ({split})"))
    mk = v1.load_mkw()
    cv2.imwrite(str(out / "mkw.png"), sheet(mk, v1.tokens(dino, mk, 1, dev), band_tokens(dino, mk, "mkw", dev), C1, C2,
                                            "mkw", "Mario Kart Wii"))
    # cost of the band pass for a batch of 8
    import time
    b8 = frames["lighthouse"][:8]
    for _ in range(3): band_tokens(dino, b8, "stk", dev)
    torch.cuda.synchronize(); ts = []
    for _ in range(20):
        t0 = time.perf_counter(); band_tokens(dino, b8, "stk", dev); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    print("band DINO batch8 ms", round(1e3 * float(np.median(ts)), 1))


if __name__ == "__main__":
    main()
