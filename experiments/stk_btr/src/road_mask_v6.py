"""Road mask v6: DINO clusters seeded from FOUR small regions around the kart (behind, front, left, right), then a
classical, edge-aware refinement so the boundary follows the real track edges instead of 14-px patch steps.

  python road_mask_v6.py --out /path/to/stk_btr/runs/road_mask_v6

1. Coarse mask (patch grid, 10x19 or 15x28): k-means (16, cosine, fit on the 4 training tracks only). Each seed's
   dominant cluster (>= 50% of the seed) counts as road; union over the 4 seeds. Mask = road-cluster patches +
   kart box, connected to any seed.
2. Refinement, two classical options (both seeded by step 1, no training):
   a. Guided filter (He et al. 2010) on the upsampled coarse mask with the grey image as guide: edge-aware
      smoothing, cheap (box filters only). Cf. "Boosting Unsupervised Segmentation Learning" (guided filter on
      DINO-based masks, arXiv 2404.03392).
   b. GrabCut (Rother et al. 2004) initialised from the coarse mask: colour GMMs for road / not-road plus a
      contrast-sensitive edge term, so the boundary snaps to image edges. Sure road = behind seed + kart box +
      eroded coarse core; sure not-road = non-road patches above the front seed (sky, walls, scenery).
   (Vanishing-point / RANSAC boundary-line fits were considered; they assume a straight road, which our tracks and
   hairpins are not, so they are not used.)
3. Colour check (v6.1): a front/left/right seed only counts if its mean Lab colour is within COLOR_TAU of the
   behind seed (same road surface); otherwise it is dropped (grey cross). Stops a side seed on grass/snow from
   turning the whole off-road into "road" on narrow roads.
Sheet columns: seeds | clusters (white = road clusters) | coarse grid | Canny edges | guided filter | GrabCut
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import road_mask as v1  # noqa: E402
from depth_da import load_dino  # noqa: E402
from road_mask_v2 import PAL  # noqa: E402

K, FRAC, HOLE_PX = 16, 0.5, 150
COLOR_TAU = 22.0    # max Lab distance between a side/front seed and the behind seed for that seed to count
GAMES = {   # fractions of the frame (y0, y1, x0, x1)
    "stk": dict(kart=(0.50, 0.67, 0.44, 0.56),
                seeds={"behind": (0.70, 1.00, 0.40, 0.60), "front": (0.42, 0.49, 0.45, 0.55),
                       "left": (0.52, 0.64, 0.36, 0.43), "right": (0.52, 0.64, 0.57, 0.64)}),
    "mkw": dict(kart=(0.52, 1.00, 0.40, 0.60),
                seeds={"behind": (0.62, 0.85, 0.30, 0.40), "front": (0.40, 0.52, 0.45, 0.55),
                       "left": (0.62, 0.80, 0.30, 0.38), "right": (0.62, 0.80, 0.62, 0.70)}),
}
COLOR_CHECK = True
SCOL = {"behind": (255, 220, 0), "front": (255, 0, 255), "left": (0, 255, 255), "right": (0, 255, 255)}


def box(gh, gw, b):
    """patches whose centre lies inside the box; at least the patch containing the box centre"""
    y0, y1, x0, x1 = b
    cy, cx = (np.arange(gh) + 0.5) / gh, (np.arange(gw) + 0.5) / gw
    m = ((cy >= y0) & (cy <= y1))[:, None] & ((cx >= x0) & (cx <= x1))[None]
    if not m.any():
        m[min(gh - 1, int((y0 + y1) / 2 * gh)), min(gw - 1, int((x0 + x1) / 2 * gw))] = True
    return m


def pix_box(H, W, b):
    y0, y1, x0, x1 = b
    m = np.zeros((H, W), bool)
    m[int(y0 * H):int(np.ceil(y1 * H)), int(x0 * W):int(np.ceil(x1 * W))] = True
    return m


def seed_color(rgb_lab, m, kart_px):
    H, W = rgb_lab.shape[:2]
    mu = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool) & ~kart_px
    return rgb_lab[mu].mean(0) if mu.any() else None


def coarse(tok, C, g, rgb=None):
    """rgb given: a front/left/right seed only counts if its mean Lab colour is within COLOR_TAU of the behind
    seed's (it lies on the same road surface). Rejected seeds are returned in 'rejected'."""
    gh, gw, D = tok.shape
    lab = (tok.reshape(-1, D) @ C.T).argmax(1).reshape(gh, gw)
    kart = box(gh, gw, GAMES[g]["kart"])
    seeds = {k: box(gh, gw, b) & ~kart for k, b in GAMES[g]["seeds"].items()}
    rejected = []
    if rgb is not None:
        H, W = rgb.shape[:2]
        Lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        Lab[..., 0] *= 100 / 255; Lab[..., 1:] -= 128
        kpx = pix_box(H, W, GAMES[g]["kart"])
        ref = seed_color(Lab, seeds["behind"], kpx)
        for k in list(seeds):
            if k == "behind" or ref is None:
                continue
            c = seed_color(Lab, seeds[k], kpx)
            if c is None or np.linalg.norm(c - ref) > COLOR_TAU:
                rejected.append(k)
                seeds.pop(k)
    road_c = set()
    for m in seeds.values():
        if m.any():
            cnt = np.bincount(lab[m], minlength=len(C)) / m.sum()
            c = np.flatnonzero(cnt >= FRAC)
            road_c |= set((c if len(c) else [cnt.argmax()]))
    road_c = np.array(sorted(road_c))
    anyseed = kart.copy()
    for m in seeds.values():
        anyseed |= m
    grid = v1.connected_to(np.isin(lab, road_c) | kart, anyseed)
    coarse.rejected = rejected
    return lab, road_c, seeds, kart, grid


def guided_filter(I, p, r=5, eps=1e-3):
    """He et al. 2010, grey guide I in [0,1], input p in [0,1]"""
    f = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1))
    mI, mp = f(I), f(p)
    a = (f(I * p) - mI * mp) / (f(I * I) - mI * mI + eps)
    b = mp - a * mI
    return f(a) * I + f(b)


def fill_holes(m):
    inv = (~m).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < HOLE_PX and st[i, cv2.CC_STAT_TOP] > 0:
            m[cc == i] = True
    return m


def refine(rgb, grid, g, lab, road_c):
    H, W = rgb.shape[:2]
    p = cv2.resize(grid.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    gf = guided_filter(grey, p) >= 0.5
    kpx = pix_box(H, W, GAMES[g]["kart"])
    seedpx = pix_box(H, W, GAMES[g]["seeds"]["behind"])
    gf = fill_holes(v1.connected_to(gf | kpx, seedpx | kpx))
    # GrabCut
    gm = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    up = p >= 0.5
    gm[up] = cv2.GC_PR_FGD
    core = cv2.erode(up.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    gm[core] = cv2.GC_FGD
    gm[seedpx & up] = cv2.GC_FGD
    gm[kpx] = cv2.GC_FGD
    nonroad = cv2.resize((~np.isin(lab, road_c)).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    top = np.zeros((H, W), bool); top[:int(GAMES[g]["seeds"]["front"][0] * H)] = True
    gm[nonroad & top & ~up] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), gm, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        gc = (gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)
    except cv2.error:
        gc = up
    gc = fill_holes(v1.connected_to(gc | kpx, seedpx | kpx))
    return gf, gc


def ov(rgb, m):
    """blue overlay (green is invisible on grass) with a white outline"""
    H, W = rgb.shape[:2]
    if m.shape != (H, W):
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    o = rgb.copy()
    o[m] = (0.4 * o[m] + 0.6 * np.array([40, 90, 255])).astype(np.uint8)
    o[cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)] = (255, 255, 255)
    return o


def draw_seeds(rgb, g, gh, gw, rejected=()):
    o = rgb.copy(); H, W = o.shape[:2]
    ph, pw = H / gh, W / gw
    kart = box(gh, gw, GAMES[g]["kart"])
    for k, b in GAMES[g]["seeds"].items():
        for r, c in np.argwhere(box(gh, gw, b) & ~kart):
            x0, y0, x1, y1 = int(c * pw), int(r * ph), int((c + 1) * pw), int((r + 1) * ph)
            if k in rejected:      # seed dropped by the colour check: grey cross
                cv2.line(o, (x0, y0), (x1 - 1, y1 - 1), (90, 90, 90), 1); cv2.line(o, (x0, y1 - 1), (x1 - 1, y0), (90, 90, 90), 1)
                continue
            sl = (slice(y0, y1), slice(x0, x1))
            o[sl] = (0.55 * o[sl] + 0.45 * np.array(SCOL[k])).astype(np.uint8)
    y0, y1, x0, x1 = GAMES[g]["kart"]
    cv2.rectangle(o, (int(x0 * W), int(y0 * H)), (int(x1 * W) - 1, int(y1 * H) - 1), (255, 40, 40), 1)
    return o


def edges_img(rgb):
    e = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0), 40, 110)
    o = (rgb * 0.45).astype(np.uint8)
    o[e > 0] = (255, 255, 255)
    return o


def sheet(imgs, toks, C, g, title, tag):
    names = ["seeds: behind=yellow front=magenta left/right=cyan", "clusters (white = road)", f"coarse grid {tag}",
             "Canny edges", f"guided filter {tag}", f"GrabCut {tag}"]
    rows, tg, tc = [], [], []
    for i, rgb in enumerate(imgs):
        H, W = rgb.shape[:2]
        gh, gw = toks[i].shape[:2]
        lab, road_c, seeds, kart, grid = coarse(toks[i], C, g, rgb if COLOR_CHECK else None)
        rej = list(coarse.rejected)
        t0 = time.perf_counter(); gf, _ = refine(rgb, grid, g, lab, road_c); tg.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); _, gc = refine(rgb, grid, g, lab, road_c); tc.append(time.perf_counter() - t0)
        cl = cv2.resize(PAL[lab % len(PAL)], (W, H), interpolation=cv2.INTER_NEAREST)
        rc = cv2.resize(np.isin(lab, road_c).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        cl[cv2.morphologyEx(rc, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)] = (255, 255, 255)
        cols = [draw_seeds(rgb, g, gh, gw, rej), cl, ov(rgb, grid), edges_img(rgb), ov(rgb, gf), ov(rgb, gc)]
        cols = [v1.label(c, ((title + " | ") if k == 0 else "") + names[k] if i == 0 else "") for k, c in enumerate(cols)]
        rows.append(np.concatenate([np.pad(c, ((2, 2), (2, 2), (0, 0))) for c in cols], 1))
    return cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), np.median(tg), np.median(tc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--no_color_check", action="store_true")
    args = ap.parse_args()
    global COLOR_CHECK
    COLOR_CHECK = not args.no_color_check
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tag = "10x19" if args.scale == 1 else f"{args.scale}x"
    dev = torch.device("cuda")
    dino = load_dino(dev)
    frames = {t: np.load(v1.FRAMES / f"frames_{t}.npy") for t in v1.TRAIN + v1.HELD}
    T = {t: v1.tokens(dino, f, args.scale, dev) for t, f in frames.items()}
    C = v1.kmeans(np.concatenate([T[t].reshape(-1, 384) for t in v1.TRAIN]), K)
    np.savez(out / "road_clusters_v6.npz", C=C)
    idx = np.linspace(4, 60, args.rows).astype(int)
    tgs, tcs = [], []
    for t in v1.TRAIN + v1.HELD:
        split = "train" if t in v1.TRAIN else "HELD-OUT"
        img, a, b = sheet(frames[t][idx], T[t][idx], C, "stk", f"{t} ({split})", tag)
        cv2.imwrite(str(out / f"{t}.png"), img); tgs.append(a); tcs.append(b)
    mk = v1.load_mkw()
    img, _, _ = sheet(mk, v1.tokens(dino, mk, args.scale, dev), C, "mkw", "Mario Kart Wii", tag)
    cv2.imwrite(str(out / "mkw.png"), img)
    print(f"refine ms/frame (CPU, incl. both): guided ~{1e3 * np.median(tgs):.1f}, grabcut ~{1e3 * np.median(tcs):.1f}")


if __name__ == "__main__":
    main()
