"""Masks vs the exact road masks of the pv3 validation tracks (12 generated tracks never used for training).
  KB_MASK=v11 python eval_pv3_gt.py --out <runs/mask_v11/gt/v11>
Per track and overall, at the policy's 140x75:
  iou        road IoU over the whole frame (kart box left out)
  iou_up     road IoU in the upper half of the frame (far road; v9 / v10 cut everything above 35%)
  prec_up / rec_up   precision / recall of road in the upper half
  agree_on / agree_off  as eval_mask_bank.py (under-kart call vs the game's flag)
  empty, flicker
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_pv3_tokens as bt
VAL = HERE.parent / "runs/pv3/collect_val.txt"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--list", default=str(VAL))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    import road_probe as rp
    cv2.setNumThreads(2)
    pm = rp.ProbeMasker("cuda", threads=1, game="stk", post_size=(140, 75))
    kp = pm.v6.pix_box(75, 140, pm.v6.GAMES["stk"]["kart"])
    res, tot = {}, dict(i=0, u=0, iu=0, uu=0, tp=0, pp=0, gp=0)
    for t in [l.strip() for l in open(a.list) if l.strip()]:
        rgb, gt = bt.load_track(t)
        flags = np.load(bt.DATA / f"{t}_drive.npz")["on_road"][2::3][:len(rgb)]
        gt = np.stack([cv2.resize(g.astype(np.float32), (140, 75), interpolation=cv2.INTER_AREA) >= 0.5 for g in gt])
        pm.mem.pop(0, None); pm.ovl.clear()
        roads, ons = [], []
        for k in range(0, len(rgb), 32):
            ch = rgb[k:k + 32]
            if pm.v10:
                ch = np.stack([pm.clean(fr[None])[0] for fr in ch])
            toks = pm.v1.tokens(pm.dino, ch, pm.scale, pm.device)
            for j in range(len(ch)):
                r, on = pm._one(ch[j], toks[j], stream=0); roads.append(r); ons.append(on)
        R = np.stack(roads) & ~kp; G = gt & ~kp; ons = np.array(ons)
        up = np.zeros((75, 140), bool); up[:37] = True
        m = dict(i=(R & G).sum(), u=(R | G).sum(), iu=(R & G & up).sum(), uu=((R | G) & up).sum(),
                 tp=(R & G & up).sum(), pp=(R & up).sum(), gp=(G & up).sum())
        for k_ in tot: tot[k_] += int(m[k_])
        sh = R.reshape(len(R), -1).mean(1)
        inter = (R[1:] & R[:-1]).sum((1, 2)); uni = (R[1:] | R[:-1]).sum((1, 2))
        res[t] = dict(iou=m["i"] / max(m["u"], 1), iou_up=m["iu"] / max(m["uu"], 1), prec_up=m["tp"] / max(m["pp"], 1),
                      rec_up=m["tp"] / max(m["gp"], 1), agree_on=float(ons[flags].mean()) if flags.any() else None,
                      agree_off=float((~ons[~flags]).mean()) if (~flags).any() else None, n_off=int((~flags).sum()),
                      empty=float((sh < 0.03).mean()), flicker=float(np.mean(1 - inter / np.maximum(uni, 1))))
        res[t] = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in res[t].items()}
        np.savez_compressed(out / f"{t}.npz", road=np.stack(roads).astype(np.uint8))
        print(t, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[t].items()}), flush=True)
    on = [v["agree_on"] for v in res.values() if v["agree_on"] is not None]
    off = sum(v["agree_off"] * v["n_off"] for v in res.values() if v["agree_off"] is not None) / max(1, sum(v["n_off"] for v in res.values()))
    res["ALL"] = dict(iou=tot["i"] / tot["u"], iou_up=tot["iu"] / tot["uu"], prec_up=tot["tp"] / max(tot["pp"], 1),
                      rec_up=tot["tp"] / tot["gp"], agree_on=float(np.mean(on)), agree_off=off,
                      empty=float(np.mean([v["empty"] for v in res.values()])), flicker=float(np.mean([v["flicker"] for v in res.values()])))
    print("ALL", json.dumps({k: round(v, 3) for k, v in res["ALL"].items()}), flush=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
