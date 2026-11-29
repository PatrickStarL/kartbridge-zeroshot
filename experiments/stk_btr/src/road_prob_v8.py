"""Road mask v8: only P(road) (DINO prior + per-frame colour model, road_edges.road_prob), tuned, plus Canny.
No Hough, no RANSAC.

  python road_prob_v8.py --out /path/to/stk_btr/runs/road_prob_v8

P(road) = w_c * P_colour + (1 - w_c) * DINO prior.
Sheet 1 (sweep.png): colour weight w_c in {0.5, 0.65, 0.8} x threshold in {0.5, 0.6}.
Sheet 2 (final.png), with the chosen w_c / threshold:
  a. P(road) thresholded (connected to the kart seed)
  b. + Canny regions: Canny edges (edge-preserving blur, grey + Lab a/b, short chains removed) cut the image into
     regions; each region's mean P is blended with the pixel P, so an object bounded by edges (books on the floor)
     is accepted or rejected as a whole instead of pixel by pixel
  c. + divider bridging and hysteresis: a horizontal closing of width GAP is applied to the STRONG road (>= HI) only,
     so a thin divider with strong road on both sides is bridged but a white edge line with grass behind it is not;
     then weak pixels (>= LO) attached to that strong road are added
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import road_mask as v1  # noqa: E402
import road_mask_v6 as v6  # noqa: E402
import road_edges as re_  # noqa: E402
from depth_da import load_dino  # noqa: E402

W_C, THR = 0.65, 0.6           # chosen after the sweep
HI, LO = 0.6, 0.5
GAP = 9                        # horizontal closing width (px) for thin dividers


def colour_prob(rgb, prior):
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB)
    q = (lab // 16).astype(np.int32)
    idx = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    core = cv2.erode((prior > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    outside = ~cv2.dilate((prior > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    hr = np.bincount(idx[core], minlength=4096).astype(np.float32) + 0.5
    hn = np.bincount(idx[outside], minlength=4096).astype(np.float32) + 0.5
    hr /= hr.sum(); hn /= hn.sum()
    return cv2.GaussianBlur((hr / (hr + hn))[idx], (5, 5), 1.0)


def canny_edges(rgb, kpx):
    f = cv2.bilateralFilter(rgb, 7, 35, 5)
    grey = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(grey, 30, 90, L2gradient=True) > 0
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    for ch in (1, 2):
        e |= cv2.Canny(lab[..., ch], 10, 25, L2gradient=True) > 0
    e &= ~kpx
    return re_.remove_short(e, 10)


def region_mean(P, edges, min_area=15):
    """mean P inside each region bounded by Canny edges; tiny regions and edge pixels keep their own P"""
    n, cc = cv2.connectedComponents((~edges).astype(np.uint8), connectivity=4)
    s = np.bincount(cc.ravel(), weights=P.ravel(), minlength=n)
    a = np.bincount(cc.ravel(), minlength=n)
    m = (s / np.maximum(a, 1))[cc]
    small = (a < min_area)[cc] | edges
    m[small] = P[small]
    return m


def seed_px(g, H, W):
    return v6.pix_box(H, W, v6.GAMES[g]["seeds"]["behind"]) | v6.pix_box(H, W, v6.GAMES[g]["kart"])


def masks(rgb, tok, C, g, w_c=W_C, thr=THR):
    H, W = rgb.shape[:2]
    prior, kpx = re_.soft_prior(rgb, tok, C, g)
    pc = colour_prob(rgb, prior)
    P = w_c * pc + (1 - w_c) * prior
    seed = seed_px(g, H, W)
    a = v6.fill_holes(v1.connected_to(P >= thr, seed))
    edges = canny_edges(rgb, kpx)
    Pr = 0.5 * P + 0.5 * region_mean(P, edges)
    b = v6.fill_holes(v1.connected_to(Pr >= thr, seed))
    # bridge thin dividers only between STRONG road on both sides (grass beyond a white edge line is not strong,
    # so edge lines are not bridged), then grow into weak pixels attached to that strong road (hysteresis)
    strong_all = Pr >= HI
    bridged = cv2.morphologyEx(strong_all.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, GAP), np.uint8)).astype(bool)
    strong = v1.connected_to(bridged, seed)
    c = v1.connected_to((Pr >= LO) | strong, strong)
    c = v6.fill_holes(c)
    return dict(P=P, Pr=Pr, edges=edges, a=a, b=b, c=c, prior=prior, pc=pc)


def pick_frames():
    picks = []
    for t in v1.TRAIN + v1.HELD:
        f = np.load(v1.FRAMES / f"frames_{t}.npy")
        idx = [8, 16, 30, 44, 56] if t in ("olivermath", "snowmountain") else [16, 44]
        picks += [(f[i], t, "stk") for i in idx]
    for t in ("proc_0340", "proc_0351"):
        f = np.load(HERE.parent / "runs" / "road_mask_v6_proc" / f"frames_{t}.npy")
        picks += [(f[16], t, "stk"), (f[44], t, "stk")]
    mk = v1.load_mkw()[[2, 6]]
    picks += [(m, "mkw", "mkw") for m in mk]
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    dino = load_dino(dev)
    C = np.load(HERE.parent / "runs" / "road_mask_v6b" / "road_clusters_v6.npz")["C"]
    picks = pick_frames()
    imgs = np.stack([p[0] for p in picks])
    toks = v1.tokens(dino, imgs, 1, dev)
    sweep, final = [], []
    for i, (rgb, name, g) in enumerate(picks):
        cols = [v1.label(rgb.copy(), name)]
        for w_c in (0.5, 0.65, 0.8):
            for thr in (0.5, 0.6):
                r = masks(rgb, toks[i], C, g, w_c, thr)
                cols.append(v1.label(v6.ov(rgb, r["a"]), f"colour {w_c:.2f} / dino {1 - w_c:.2f}, thr {thr}"))
        sweep.append(np.concatenate([np.pad(c, ((2, 2), (2, 2), (0, 0))) for c in cols], 1))
        r = masks(rgb, toks[i], C, g)
        pe = re_.heat(r["Pr"]); pe[r["edges"]] = (255, 255, 255)
        cols = [v1.label(rgb.copy(), name), v1.label(re_.heat(r["P"]), f"P (colour {W_C}, dino {1 - W_C:.2f})"),
                v1.label(v6.ov(rgb, r["a"]), f"a: P >= {THR}"), v1.label(pe, "Canny regions: region-mean P"),
                v1.label(v6.ov(rgb, r["b"]), "b: + Canny regions"),
                v1.label(v6.ov(rgb, r["c"]), f"c: + hysteresis {LO}/{HI} + gap {GAP}px")]
        final.append(np.concatenate([np.pad(c, ((2, 2), (2, 2), (0, 0))) for c in cols], 1))
    for nm, rows in (("sweep", sweep), ("final", final)):
        for k in range(0, len(rows), 9):
            cv2.imwrite(str(out / f"{nm}_{k // 9}.png"), cv2.cvtColor(np.concatenate(rows[k:k + 9], 0), cv2.COLOR_RGB2BGR))
    print(len(picks), "frames")


if __name__ == "__main__":
    main()
