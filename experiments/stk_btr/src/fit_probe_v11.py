"""Road detector for mask v11: one linear probe (or small MLP) on DINOv2-S patch tokens, fit on
  pv3   dense soft labels from exact road masks (build_pv3_tokens.py; 300 generated tracks, every patch of the frame),
  stk   the old under-the-kart labels of SuperTuxKart's real tracks (collect_road_probe.py),
  mkw   the under-the-kart labels of the 8 Mario Kart training tracks (collect_probe_mkw.py).
Each source gets the same total weight, each class within a source too.
Reports: pv3 validation tracks (dense, 12 unseen generated tracks), STK real tracks held out (zengarden, cocoa_temple,
xr591), Mario Kart unseen tracks; accuracy, road recall, not-road recall (labels thresholded at 0.5), and the pv3
upper-image accuracy.
  python fit_probe_v11.py --tok <runs/pv3/tok_s1> --model linear|mlp [--hidden 64] [--save road_probe_v11.npz]
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import road_probe as rp
from fit_joint_probe import MKW_TRAIN, MKW_TEST
D = HERE.parent / "runs/road_probe"


def metrics(p, y):
    yb = y > 0.5; pb = p > 0.5
    return f"acc {np.mean(pb == yb):.3f} road {np.mean(pb[yb]):.3f} not {np.mean(~pb[~yb]):.3f}"


def train(X, y, wt, model, hidden, epochs, dev, l2=1e-4, seed=0):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float16, device=dev); yt = torch.tensor(y, dtype=torch.float32, device=dev)
    wt = torch.tensor(wt / wt.mean(), dtype=torch.float32, device=dev)
    d = X.shape[1]
    if model == "linear":
        net = torch.nn.Linear(d, 1)
    else:
        net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=l2)
    n = len(X); bs = 8192
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    for s in range(steps):
        i = torch.randint(0, n, (bs,), device=dev)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[i].float())[:, 0], yt[i], reduction="none") * wt[i]).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


@torch.no_grad()
def predict(net, X, dev):
    out = []
    for k in range(0, len(X), 65536):
        out.append(torch.sigmoid(net(torch.tensor(X[k:k + 65536], dtype=torch.float32, device=dev))[:, 0]).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, help="prefix: <tok>_train.npz and <tok>_val.npz from build_pv3_tokens.py")
    ap.add_argument("--model", default="linear"); ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6); ap.add_argument("--sources", default="pv3,stk,mkw")
    ap.add_argument("--save", default=""); ap.add_argument("--scale", type=float, default=1)
    ap.add_argument("--wsrc", default="", help="source weights, e.g. pv3:1,stk:2,mkw:1 (default all 1)")
    ap.add_argument("--negw", type=float, default=1.0, help="weight of the not-road class vs road within a source")
    a = ap.parse_args()
    dev = torch.device("cuda")
    tr = np.load(a.tok + "_train.npz"); va = np.load(a.tok + "_val.npz")
    Xs, ys, ns = rp.load(D / "data")
    Xm, ym, nm = rp.load(D / "data_mkw")
    stk_val = np.isin(ns, rp.VAL_TRACKS)
    src = a.sources.split(",")
    parts = []
    if "pv3" in src: parts.append((tr["X"], tr["y"].astype(np.float32), "pv3"))
    if "stk" in src: parts.append((Xs[~stk_val].astype(np.float16), ys[~stk_val], "stk"))
    if "mkw" in src:
        m = np.isin(nm, MKW_TRAIN); parts.append((Xm[m].astype(np.float16), ym[m], "mkw"))
    X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    ws = {k: float(v) for k, v in (x.split(":") for x in a.wsrc.split(",") if x)}
    wt = np.zeros(len(y), np.float32); o = 0
    for Xp, yp, nm_ in parts:
        for c in (0, 1):
            m = (yp > 0.5) == c
            wt[o:o + len(yp)][m] = ws.get(nm_, 1.0) * (a.negw if c == 0 else 1.0) / (2 * len(parts) * max(m.sum(), 1))
        o += len(yp)
    print(f"train patches: " + ", ".join(f"{nm_} {len(yp)}" for _, yp, nm_ in parts), flush=True)
    net = train(X, y, wt, a.model, a.hidden, a.epochs, dev)
    pv = predict(net, va["X"].astype(np.float32), dev); up = va["row"] < 0.4
    print(f"{a.model:6s} {a.sources:12s} | pv3 val all {metrics(pv, va['y'])} | upper {metrics(pv[up], va['y'][up])}")
    ps = predict(net, Xs[stk_val], dev); pm_ = predict(net, Xm[np.isin(nm, MKW_TEST)], dev)
    print(f"{'':19s} | STK real held out {metrics(ps, ys[stk_val])} | MKW unseen {metrics(pm_, ym[np.isin(nm, MKW_TEST)])}", flush=True)
    if a.save:
        sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        if a.model == "linear":
            np.savez(a.save, w=sd["weight"][0], b=np.float32(sd["bias"][0]), scale=np.float32(a.scale))
        else:
            np.savez(a.save, w1=sd["0.weight"].T, b1=sd["0.bias"], w=sd["2.weight"][0], b=np.float32(sd["2.bias"][0]),
                     scale=np.float32(a.scale))
        print("->", a.save)


if __name__ == "__main__":
    main()
