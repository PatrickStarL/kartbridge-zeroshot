"""DINO patch tokens + dense road labels from the pv3 collection (collect_pv3.py), for the v11 road detector.
Label of a patch = share of its pixels that are road in the exact mask (soft label). Per frame (every 2nd saved frame)
48 patches: 16 from the upper 40% of the image (far road, sky, walls, trees), 32 from below; the kart box is skipped.
  python build_pv3_tokens.py --list <runs/pv3/collect_train.txt> --scale 1 --out <runs/pv3/tok_s1_train.npz>
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "runs/pv3/data"
KART = (0.50, 0.67, 0.44, 0.56)


def load_track(t):
    a = np.load(DATA / f"{t}_drive.npz"); s = np.load(DATA / f"{t}_seg.npz")
    road = np.unpackbits(s["road"], axis=-1)[..., :266].astype(bool)
    n = min(len(a["rgb"]), len(road))
    if "dloc" in s and (s["dloc"] > 0.05).any():          # replay drifted: keep the frames before it
        n = min(n, int(np.argmax(s["dloc"] > 0.05)))
    return a["rgb"][:n], road[:n]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--scale", type=float, default=1)
    ap.add_argument("--out", required=True); ap.add_argument("--every", type=int, default=2); ap.add_argument("--per", type=int, default=48)
    a = ap.parse_args()
    import torch, road_mask as v1
    from depth_da import load_dino
    dev = torch.device("cuda"); dino = load_dino(dev)
    X, Y, ROW, NAME = [], [], [], []
    rng = np.random.default_rng(0)
    for t in [l.strip() for l in open(a.list) if l.strip()]:
        if not (DATA / f"{t}_seg.npz").exists():
            print("missing", t, flush=True); continue
        rgb, road = load_track(t)
        rgb, road = rgb[::a.every], road[::a.every]
        tk = v1.tokens(dino, rgb, a.scale, dev)
        gh, gw = tk.shape[1:3]
        lab = np.stack([cv2.resize(r.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA) for r in road])
        yy, xx = np.mgrid[0:gh, 0:gw]
        kart = (yy >= int(KART[0] * gh)) & (yy < int(np.ceil(KART[1] * gh))) & (xx >= int(KART[2] * gw)) & (xx < int(np.ceil(KART[3] * gw)))
        top = (yy < 0.4 * gh) & ~kart; bot = (yy >= 0.4 * gh) & ~kart
        it, ib = np.flatnonzero(top), np.flatnonzero(bot)
        nt = a.per // 3
        for j in range(len(tk)):
            sel = np.r_[rng.choice(it, nt, replace=False), rng.choice(ib, a.per - nt, replace=False)]
            X.append(tk[j].reshape(-1, tk.shape[-1])[sel].astype(np.float16)); Y.append(lab[j].reshape(-1)[sel])
            ROW.append((sel // gw) / gh)
        NAME += [t] * (len(tk) * a.per)
        print(t, len(tk), "frames", flush=True)
    np.savez(a.out, X=np.concatenate(X), y=np.concatenate(Y).astype(np.float16), row=np.concatenate(ROW).astype(np.float16),
             name=np.array(NAME))
    print("->", a.out, flush=True)


if __name__ == "__main__":
    main()
