"""Spot-check the geometric masks collected in STK 1.5 (scripts/seg_collect_stk15.py).

Run on the cloud machine from qilin's checkout:
    uv run --no-sync python ~/kb/scripts/seg_spotcheck_stk15.py --data runs/data/seg_frames_train --out ~/kb/results/spotcheck

1. Per-track checks over every frame of every finished log (no game needed):
     track_share        mean share of track pixels
     empty_on_road      on-road frames (the game's own flag) with under 2% track pixels: a label that is missing
     ahead_missing      on-road frames where the ground just ahead of the kart (rows 50-62, columns 50-90 of 140x75)
                        is under half track or kart: the road under the kart not labelled
     ahead_offroad      off-road frames where that ground is fully track: plausible at a road edge, suspicious if high
     sky_low            share of sky in the bottom third of the frame (should be about 0)
   Tracks past a threshold are listed as suspect.
2. Pictures: RANDOM tracks chosen at random (seed printed) and the WORST suspect tracks, two random frames each.
   Each row: frame | frame with the mask tinted (red track, green kart, blue sky) | the mask alone.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

RANDOM, WORST, SCALE = 8, 4, 2
LIMITS = {"empty_on_road": 0.05, "ahead_missing": 0.2, "sky_low": 0.02}


def checks(z):
    seg = z["seg"].astype(np.float32) / 255
    on = z["on_road"].astype(bool)
    track = seg[:, 0].mean((1, 2))
    ahead = (seg[:, 0, 50:62, 50:90] + seg[:, 1, 50:62, 50:90]).mean((1, 2))
    return {"frames": int(len(on)), "on_road": float(on.mean()), "track_share": float(track.mean()),
            "empty_on_road": float(((track < 0.02) & on).sum() / max(on.sum(), 1)),
            "ahead_missing": float(((ahead < 0.5) & on).sum() / max(on.sum(), 1)),
            "ahead_offroad": float(((ahead > 0.95) & ~on).sum() / max((~on).sum(), 1)),
            "sky_low": float(seg[:, 2, 50:].mean())}


def row(frame, seg, label):
    f = frame.transpose(1, 2, 0).astype(np.float32)
    s = seg.astype(np.float32) / 255
    tint = f.copy()
    for c, colour in enumerate(((230, 40, 40), (40, 220, 60), (50, 110, 240))):
        tint = tint * (1 - 0.6 * s[c, ..., None]) + 0.6 * s[c, ..., None] * np.array(colour)
    mask = np.zeros_like(f)
    for c, colour in enumerate(((230, 40, 40), (40, 220, 60), (50, 110, 240))):
        mask += s[c, ..., None] * np.array(colour)
    panels = [p.clip(0, 255).astype(np.uint8).repeat(SCALE, 0).repeat(SCALE, 1) for p in (f, tint, mask)]
    image = Image.fromarray(np.concatenate(panels, 1))
    ImageDraw.Draw(image).text((4, 2), label, fill=(255, 255, 0))
    return np.asarray(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 10 ** 6)
    rng = np.random.default_rng(seed)
    paths = sorted(args.data.glob("*.npz"))
    report = {p.stem: checks(np.load(p)) for p in paths}
    suspect = {t: r for t, r in report.items() if any(r[k] > v for k, v in LIMITS.items())}
    keys = ("track_share", "empty_on_road", "ahead_missing", "ahead_offroad", "sky_low")
    print(f"{len(report)} tracks, {sum(r['frames'] for r in report.values())} frames; seed {seed}")
    for k in keys:
        v = np.array([r[k] for r in report.values()])
        print(f"  {k:14s} median {np.median(v):.3f}  90th pct {np.percentile(v, 90):.3f}  max {v.max():.3f}")
    print(f"suspect tracks ({len(suspect)}), limits {LIMITS}:")
    for t, r in sorted(suspect.items(), key=lambda kv: -kv[1]["ahead_missing"]):
        print(f"  {t:36s} " + "  ".join(f"{k} {r[k]:.2f}" for k in keys) + f"  on_road {r['on_road']:.2f}")
    worst = sorted(suspect, key=lambda t: -max(report[t][k] / v for k, v in LIMITS.items()))[:WORST]
    pool = [t for t in report if t not in worst]
    chosen = [(t, "random") for t in rng.choice(pool, min(RANDOM, len(pool)), replace=False)] + [(t, "suspect") for t in worst]
    rows = []
    for t, why in chosen:
        z = np.load(args.data / f"{t}.npz")
        for i in sorted(rng.choice(len(z["seg"]), 2, replace=False)):
            rows.append(row(z["frame"][i], z["seg"][i], f"{why}: {t} #{i} on_road={bool(z['on_road'][i])}"))
    half = (len(rows) + 1) // 2
    for k, part in enumerate((rows[:half], rows[half:])):
        if part:
            Image.fromarray(np.concatenate(part, 0)).save(args.out / f"sheet{k + 1}.png")
    (args.out / "checks.json").write_text(json.dumps({"seed": seed, "limits": LIMITS, "chosen": chosen,
                                                      "suspect": sorted(suspect), "tracks": report}, indent=1))
    print("pictures:", ", ".join(f"{why} {t}" for t, why in chosen))


if __name__ == "__main__":
    main()
