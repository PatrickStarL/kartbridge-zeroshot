"""Step 1 of v7 rework: get clean ROAD-BORDER edges before any line / curve fitting.

  python road_edges.py --out /path/to/stk_btr/runs/road_edges

Edge variants compared on the same frames (columns):
  A. v7 edges: Canny on blurred grey (40/110) OR Canny on Lab a/b (12/30). Fires on texture, both sides of white
     lines and the kart.
  B. Clean Canny: bilateral filter (keeps borders, flattens texture), automatic thresholds from the median gradient,
     kart box removed, edge chains shorter than MIN_LEN px removed.
  C. Road probability: colour model of the road (Lab histogram of the eroded v6 prior = road, outside the dilated
     prior = not road -> P(road | colour)), averaged with the soft v6 prior; its 0.5 contour is a semantic border.
  D. Road-border edges = B edges that lie within TOL px of the C border: Canny's exact position, kept only where the
     road model says road meets not-road.
Frames: 2 per track from the 4 real training tracks, 2 held-out tracks, 2 generated tracks and Mario Kart Wii.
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
from depth_da import load_dino  # noqa: E402

MIN_LEN, TOL = 12, 3


def soft_prior(rgb, tok, C, g):
    lab, road_c, seeds, kart, grid = v6.coarse(tok, C, g, rgb)
    H, W = rgb.shape[:2]
    p = cv2.resize(grid.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    return np.clip(v6.guided_filter(grey, p), 0, 1), v6.pix_box(H, W, v6.GAMES[g]["kart"])


def edges_v7(rgb):
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.2)
    e = cv2.Canny(grey, 40, 110) > 0
    lab = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB), (5, 5), 1.2)
    for ch in (1, 2):
        e |= cv2.Canny(lab[..., ch], 12, 30) > 0
    return e


def remove_short(e, min_len):
    n, cc, st, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) >= min_len
    return keep[cc]


def edges_clean(rgb, kpx):
    f = cv2.bilateralFilter(rgb, 9, 40, 7)
    grey = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    hi = float(np.percentile(mag, 90)); lo = 0.4 * hi
    e = cv2.Canny(grey, lo, hi, L2gradient=True) > 0
    lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB)
    for ch in (1, 2):    # colour borders, thresholds also relative to the channel's own gradients
        c = lab[..., ch]
        m = np.hypot(cv2.Sobel(c, cv2.CV_32F, 1, 0), cv2.Sobel(c, cv2.CV_32F, 0, 1))
        h2 = max(float(np.percentile(m, 95)), 20.0)
        e |= cv2.Canny(c, 0.4 * h2, h2, L2gradient=True) > 0
    e &= ~cv2.dilate(kpx.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return remove_short(e, MIN_LEN)


def road_prob(rgb, prior):
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB)
    q = (lab // 16).astype(np.int32)
    idx = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    core = cv2.erode((prior > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    outside = ~cv2.dilate((prior > 0.5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    hr = np.bincount(idx[core], minlength=4096).astype(np.float32) + 0.5
    hn = np.bincount(idx[outside], minlength=4096).astype(np.float32) + 0.5
    hr /= hr.sum(); hn /= hn.sum()
    pc = (hr / (hr + hn))[idx]
    pc = cv2.GaussianBlur(pc, (5, 5), 1.0)
    return 0.5 * pc + 0.5 * prior


def border_of(p):
    m = (p >= 0.5).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)


def road_border_edges(clean, prob):
    near = cv2.dilate(border_of(prob).astype(np.uint8), np.ones((2 * TOL + 1, 2 * TOL + 1), np.uint8)).astype(bool)
    return remove_short(clean & near, MIN_LEN // 2)


def show(rgb, e, col=(255, 255, 255)):
    o = (rgb * 0.4).astype(np.uint8)
    o[e] = col
    return o


def heat(p):
    return np.ascontiguousarray(cv2.applyColorMap((np.clip(p, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, :, ::-1])


def run_frames(frames, toks, C, g, names):
    rows = []
    for i, rgb in enumerate(frames):
        prior, kpx = soft_prior(rgb, toks[i], C, g)
        A = edges_v7(rgb)
        B = edges_clean(rgb, kpx)
        P = road_prob(rgb, prior)
        D = road_border_edges(B, P)
        pc = heat(P); pc[border_of(P)] = (255, 255, 255)
        cols = [rgb.copy(), show(rgb, A), show(rgb, B), pc, show(rgb, D, (60, 255, 60))]
        heads = ["frame", "A: v7 edges", "B: clean Canny", "C: road probability (white = 0.5)", "D: road-border edges"]
        cols = [v1.label(c, (names[i] + " | " if k == 0 else "") + heads[k] if True else "") for k, c in enumerate(cols)]
        rows.append(np.concatenate([np.pad(c, ((2, 2), (2, 2), (0, 0))) for c in cols], 1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    dino = load_dino(dev)
    C = np.load(HERE.parent / "runs" / "road_mask_v6b" / "road_clusters_v6.npz")["C"]
    picks = []
    for t in v1.TRAIN + v1.HELD:
        f = np.load(v1.FRAMES / f"frames_{t}.npy")
        picks += [(f[16], t), (f[44], t)]
    for t in ("proc_0340", "proc_0351"):
        f = np.load(HERE.parent / "runs" / "road_mask_v6_proc" / f"frames_{t}.npy")
        picks += [(f[16], t), (f[44], t)]
    stk = np.stack([p[0] for p in picks])
    rows = run_frames(stk, v1.tokens(dino, stk, 1, dev), C, "stk", [p[1] for p in picks])
    mk = v1.load_mkw()[[2, 4, 6, 10]]
    rows += run_frames(mk, v1.tokens(dino, mk, 1, dev), C, "mkw", ["mkw"] * len(mk))
    for k in range(0, len(rows), 8):
        cv2.imwrite(str(out / f"edges_{k // 8}.png"), cv2.cvtColor(np.concatenate(rows[k:k + 8], 0), cv2.COLOR_RGB2BGR))
    print("written", len(rows), "frames")


if __name__ == "__main__":
    main()
