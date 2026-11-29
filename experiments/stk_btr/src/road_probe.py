"""Road probe: ONE linear layer on DINOv2-S patch tokens, road vs not road, trained on self-supervised driving labels
(collect_road_probe.py: the ground behind the kart labelled by the game's is_on_road; sky/wall patches as not road).

  python road_probe.py --data /path/to/stk_btr/runs/road_probe/data \
      --out /path/to/kartbridge-probe-out    # writes road_probe.npz next to this file

Logistic regression (torch, full batch, class-balanced, small L2). Validation = 3 whole real tracks left out of the
fit, so the reported accuracy is on unseen tracks; the final probe is then refit on all collected tracks (snowmountain
and olivermath are never collected, they stay held out for the zero-shot tests).

Mask v9 (road_mask_v9): the probe replaces v8's seeds / clusters / colour check and the road memory:
  P_dino = sigmoid(w . token + b) per patch -> bilinear + guided filter -> prior; colour model from the prior;
  P = W_C * colour + (1 - W_C) * prior; Canny-region averaging; divider bridging + hysteresis as in v8;
  sky filter: nothing above SKY of the image height, and a road piece must reach the lower half of the image.
  The kart box counts as road only if the road continues right below it.
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROBE = HERE / "road_probe.npz"
W_C, HI, LO, GAP, SKY, MIN_AREA = 0.5, 0.6, 0.5, 9, 0.35, 40
VAL_TRACKS = ("zengarden", "cocoa_temple", "xr591")
# where to test "is the kart on the road": the ground right below the kart (STK); beside the bike's rear wheel in
# Mario Kart, where the bike covers the bottom centre of the screen
UNDER = {"stk": [(0.67, 0.75, 0.44, 0.56)], "mkw": [(0.80, 0.95, 0.30, 0.38), (0.80, 0.95, 0.62, 0.70)]}


def load(data, tracks=None, exclude=()):
    X, y, names = [], [], []
    for f in sorted(Path(data).glob("*.npz")):
        t = f.stem.rsplit("_", 1)[0]
        if (tracks and t not in tracks) or t in exclude:
            continue
        z = np.load(f)
        if len(z["labels"]) == 0:
            continue
        X.append(z["tokens"].astype(np.float32)); y.append(z["labels"]); names += [t] * len(z["labels"])
    return np.concatenate(X), np.concatenate(y).astype(np.float32), np.array(names)


def fit(X, y, l2=1e-4, epochs=300):
    import torch
    Xt, yt = torch.tensor(X), torch.tensor(y)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    pos = yt.mean().clamp(0.05, 0.95)
    weight = torch.where(yt > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=epochs, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, yt, weight=weight) + l2 * (w ** 2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def acc(w, b, X, y):
    p = (X @ w + b) > 0
    return float((p == (y > 0.5)).mean()), float(p[y > 0.5].mean()), float((~p[y < 0.5]).mean())


# ---------------------------------------------------------------- mask v9
def _odd(x):
    x = max(3, int(round(x)))
    return x if x % 2 else x + 1


def _fill_holes(m, max_area):
    inv = (~m).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    small = np.zeros(n, bool)
    small[1:] = (st[1:, cv2.CC_STAT_AREA] < max_area) & (st[1:, cv2.CC_STAT_TOP] > 0)
    return m | small[cc]


class ProbeMasker:
    """post_size=None: post-processing at the 266x140 input size (as tuned); post_size=(140, 75): the DINO probe still
    sees the 266x140 frame, but guided filter, colour model, Canny, region averaging and hysteresis run at the policy
    input size with every pixel size (kernels, gap, areas) scaled by the same factor - ~3-4x less CPU."""

    def __init__(self, device=None, threads=8, game="stk", post_size=None, v95=None):
        from concurrent.futures import ThreadPoolExecutor
        import torch
        import road_mask as v1
        import road_mask_v6 as v6
        import road_prob_v8 as v8
        import road_edges as re_
        from depth_da import load_dino
        self.re_short = re_.remove_short
        self.torch, self.v1, self.v6, self.v8 = torch, v1, v6, v8
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dino = load_dino(self.device)
        # mask v10 uses the probe fit on both games (fit_joint_probe.py), v11 the one fit with dense labels
        # (fit_probe_v11.py); KB_PROBE overrides
        km = os.environ.get("KB_MASK")
        dflt = {"v10": HERE / "road_probe_joint.npz", "v11": HERE / "road_probe_v11.npz"}.get(km, PROBE)
        z = np.load(os.environ.get("KB_PROBE", dflt))
        self.w, self.b = z["w"].astype(np.float32), float(z["b"])
        # v11 probe may be a small MLP (w1 (384, h), b1, w (h,), b) and may want tokens at a larger input scale
        self.mlp = (z["w1"].astype(np.float32), z["b1"].astype(np.float32)) if "w1" in z else None
        self.scale = float(os.environ.get("KB_SCALE", z["scale"] if "scale" in z else 1))
        self.game = game
        self.pool = ThreadPoolExecutor(threads)
        self.post_size = post_size
        # mask v9.5 (opt-in, KB_MASK=v95): colour can only add to the DINO prior, never pull a pixel below it, and the
        # colour model mixes this frame's road histogram 50/50 with a running average (~1.3 s), per stream
        self.v95 = (os.environ.get("KB_MASK") == "v95") if v95 is None else v95
        self.v11 = os.environ.get("KB_MASK") == "v11"       # road_mask_v11.py
        self.v10 = os.environ.get("KB_MASK") in ("v10", "v11")   # road_mask_v10.py (v11 builds on it)
        self.mem = {}          # per-race state, per stream (reset_memory pops it)
        self.ovl = {}          # v10 overlay state, per stream, kept across races

    def p_dino(self, tok):
        if self.mlp is not None:
            tok = np.maximum(tok @ self.mlp[0] + self.mlp[1], 0)
        return 1 / (1 + np.exp(-(tok @ self.w + self.b)))

    def _one(self, rgb, tok, details=False, stream=0):
        if self.v10:
            import road_mask_v10 as v10, road_mask_v11 as v11
            st = self.mem.get(stream)
            if not isinstance(st, dict):
                st = self.mem[stream] = {}
            return (v11 if self.v11 else v10).one(self, rgb, tok, st, details)
        v1, v6, v8 = self.v1, self.v6, self.v8
        if self.post_size is not None:
            rgb = cv2.resize(rgb, self.post_size, interpolation=cv2.INTER_AREA)
        H, W = rgb.shape[:2]
        f = W / 266.0                                               # pixel-size scale vs the tuned 266x140
        pd = self.p_dino(tok)                                       # (gh, gw)
        p = cv2.resize(pd.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        prior = np.clip(v6.guided_filter(grey, p, r=max(2, int(round(5 * f)))), 0, 1)
        prior[: int(SKY * H)] = 0
        kpx = v6.pix_box(H, W, v6.GAMES[self.game]["kart"])
        # colour model (road_prob_v8.colour_prob with scaled kernels)
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB)
        q = (lab // 16).astype(np.int32)
        idx = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
        k9 = np.ones((_odd(9 * f), _odd(9 * f)), np.uint8)
        core = cv2.erode((prior > 0.5).astype(np.uint8), k9).astype(bool)
        outside = ~cv2.dilate((prior > 0.5).astype(np.uint8), k9).astype(bool)
        hr = np.bincount(idx[core], minlength=4096).astype(np.float32) + 0.5
        hn = np.bincount(idx[outside], minlength=4096).astype(np.float32) + 0.5
        hr /= hr.sum(); hn /= hn.sum()
        if self.v95:
            m = self.mem.get(stream)
            m = hr if m is None else 0.95 * m + 0.05 * hr
            self.mem[stream] = m
            hr = 0.5 * hr + 0.5 * m
        pc = cv2.GaussianBlur((hr / (hr + hn))[idx], (_odd(5 * f), _odd(5 * f)), 1.0 * f)
        P = W_C * pc + (1 - W_C) * prior
        if self.v95:
            P = np.maximum(P, prior)
        P[: int(SKY * H)] = 0
        # Canny regions (road_prob_v8.canny_edges / region_mean with scaled sizes)
        fb = cv2.bilateralFilter(rgb, _odd(7 * f), 35, max(1.0, 5 * f))
        e = cv2.Canny(cv2.cvtColor(fb, cv2.COLOR_RGB2GRAY), 30, 90, L2gradient=True) > 0
        labf = cv2.cvtColor(fb, cv2.COLOR_RGB2LAB)
        for ch in (1, 2):
            e |= cv2.Canny(labf[..., ch], 10, 25, L2gradient=True) > 0
        e &= ~kpx
        edges = self.re_short(e, max(4, int(round(10 * f))))
        Pr = 0.5 * P + 0.5 * v8.region_mean(P, edges, min_area=max(4, int(round(15 * f * f))))
        if self.v95:
            Pr = np.maximum(Pr, prior)
        Pr[kpx] = prior[kpx]                                        # the kart sprite says nothing about the road
        gap = max(3, int(round(GAP * f)))
        bridged = cv2.morphologyEx((Pr >= HI).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)).astype(bool)
        n, cc, st, _ = cv2.connectedComponentsWithStats(bridged.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        min_area = max(8, int(round(MIN_AREA * f * f)))
        for i in range(1, n):          # a road piece must reach the lower half and not be tiny
            bottom = st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT]
            keep[i] = bottom >= H // 2 and st[i, cv2.CC_STAT_AREA] >= min_area
        strong = keep[cc]
        road = v1.connected_to((Pr >= LO) | strong, strong)
        road[: int(SKY * H)] = False
        road = _fill_holes(road, max(20, int(round(150 * f * f))))
        below = np.zeros((H, W), bool)
        for bx in UNDER[self.game]:
            below |= v6.pix_box(H, W, bx)
        on_road = road[below].mean() >= 0.5
        road = road | (kpx & on_road) if on_road else road & ~kpx
        if details:
            return road, on_road, dict(pd=pd, prior=prior, P=P, Pr=Pr)
        return road, on_road

    def clean(self, rgb):
        """v10: inpaint overlays (HUD) found per stream; rgb (B, H, W, 3) at the DINO input size"""
        import road_mask_v10 as v10, road_mask_v11 as v11
        v10 = v11 if self.v11 else v10
        kpx = self.v6.pix_box(rgb.shape[1], rgb.shape[2], self.v6.GAMES[self.game]["kart"])
        out = rgb.copy()
        for i in range(len(rgb)):
            ov = v10.overlay_update(self.ovl.setdefault(i, {}), rgb[i], kpx)
            out[i] = v10.clean(rgb[i], ov)
        return out

    def __call__(self, rgb):
        if self.v10:
            rgb = self.clean(rgb)
        toks = self.v1.tokens(self.dino, rgb, self.scale, self.device)
        res = list(self.pool.map(lambda i: self._one(rgb[i], toks[i], stream=i), range(len(rgb))))
        return np.stack([r[0] for r in res]), np.array([r[1] for r in res])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    X, y, names = load(a.data)
    tr, va = ~np.isin(names, VAL_TRACKS), np.isin(names, VAL_TRACKS)
    print(f"data: {len(y)} patches from {len(set(names))} tracks, {y.mean():.2f} road")
    w, b = fit(X[tr], y[tr])
    for nm, m in (("train", tr), (f"val (unseen tracks {', '.join(VAL_TRACKS)})", va)):
        a_, r_, n_ = acc(w, b, X[m], y[m])
        print(f"{nm}: accuracy {a_:.3f} | road recall {r_:.3f} | not-road recall {n_:.3f}")
    for t in VAL_TRACKS:
        m = names == t
        if m.any():
            a_, r_, n_ = acc(w, b, X[m], y[m])
            print(f"  {t}: accuracy {a_:.3f}, road recall {r_:.3f}, not-road recall {n_:.3f}")
    w, b = fit(X, y)
    np.savez(PROBE, w=w.astype(np.float32), b=np.float32(b), tracks=np.array(sorted(set(names))))
    print("final probe (all collected tracks) ->", PROBE)


if __name__ == "__main__":
    main()
