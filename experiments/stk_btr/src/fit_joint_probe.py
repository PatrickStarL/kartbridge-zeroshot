"""One road probe for both games: the SuperTuxKart probe data (all collected tracks) + Mario Kart probe data from
the TRAIN Mario Kart tracks only (collect_probe_mkw.py); the other 8 Mario Kart tracks stay unseen for testing.
Each game gets the same total weight, each class within a game too.
  python fit_joint_probe.py   -> road_probe_joint.npz next to this file
"""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import road_probe as rp
D = HERE.parent / "runs/road_probe"
MKW_TRAIN = ["mario_circuit", "n64_mario_raceway", "moo_moo_meadows", "coconut_mall", "dk_summit", "gcn_peach_beach",
             "toads_factory", "gba_shy_guy_beach"]
MKW_TEST = ["luigi_circuit", "gcn_waluigi_stadium", "ds_yoshi_falls", "warios_gold_mine", "snes_ghost_valley_2",
            "ds_delfino_square", "mushroom_gorge", "n64_sherbet_land"]


def fit_w(X, y, wt, l2=1e-4, epochs=300):
    Xt, yt, wt = torch.tensor(X), torch.tensor(y), torch.tensor(wt)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=epochs, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, weight=wt) + l2 * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def weights(y, game):
    wt = np.zeros(len(y), np.float32)
    for g in np.unique(game):
        for c in (0, 1):
            m = (game == g) & ((y > 0.5) == c)
            if m.any():
                wt[m] = 0.25 / m.sum()
    return wt * len(y)


def main():
    Xs, ys, ns = rp.load(D / "data")
    Xm, ym, nm = rp.load(D / "data_mkw")
    tr = np.isin(nm, MKW_TRAIN)
    X = np.concatenate([Xs, Xm[tr]]); y = np.concatenate([ys, ym[tr]])
    game = np.array(["stk"] * len(ys) + ["mkw"] * int(tr.sum()))
    w, b = fit_w(X, y, weights(y, game))
    z = np.load(rp.PROBE); w0, b0 = z["w"], float(z["b"])
    te = np.isin(nm, MKW_TEST)
    for name, (ww, bb) in (("STK probe (v9)", (w0, b0)), ("joint probe", (w, b))):
        print(f"{name:16s} STK all {rp.acc(ww, bb, Xs, ys)} | MKW train {rp.acc(ww, bb, Xm[tr], ym[tr])} | "
              f"MKW unseen {rp.acc(ww, bb, Xm[te], ym[te])}  (acc, road recall, not-road recall)")
    np.savez(HERE / "road_probe_joint.npz", w=w.astype(np.float32), b=np.float32(b),
             mkw_train=np.array(MKW_TRAIN), mkw_test=np.array(MKW_TEST))
    print("->", HERE / "road_probe_joint.npz")


if __name__ == "__main__":
    main()
