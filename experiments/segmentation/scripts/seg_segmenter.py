"""Train a segmenter (SegFormer-B0) that predicts the track / kart / sky masks of scripts/seg_collect.py from RGB.

Run with the main venv (torch + transformers):
    E:/kartbridge_cache/venv/Scripts/python.exe -I scripts/seg_segmenter.py

Classes: background, track, kart, sky. Targets are the soft per-pixel shares stored by seg_collect.py.
Starts from the Cityscapes-finetuned SegFormer-B0 with a new 4-class head. Frames (140x75) are scaled up to 288x160.
Augmentation is strong on appearance, aimed at another game: random colour mix (as qilin's road model), gray, gamma,
blur, noise, plus a left-right mirror.

Predictions for the 14 training tracks come from 2-fold cross-fitting: two segmenters each trained on half of the
training tracks predict the other half, so a road reader trained on predicted masks sees the errors of a segmenter on
tracks it has not seen. The held-out tracks are predicted by a third segmenter trained on all 14.
Output: <out>/<track>.npz with `seg` (N, 3, 75, 140) uint8 shares in seg_collect's format, and iou.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

CACHE = Path(os.environ.get("KARTBRIDGE_CACHE", "E:/kartbridge_cache"))
HELD_OUT = ["lighthouse", "hacienda", "zengarden", "snowtuxpeak", "scotland", "abyss"]
MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
SIZE = (160, 288)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(folder, tracks):
    rgb, seg = [], []
    for t in tracks:
        z = np.load(folder / f"{t}.npz")
        rgb.append(z["rgb"])
        seg.append(z["seg"])
    return np.concatenate(rgb), np.concatenate(seg)


def targets(seg):
    """(B, 3, H, W) uint8 shares of track, kart, sky -> (B, 4, H, W) float probabilities with background first."""
    s = seg.float() / 255
    background = (1 - s.sum(1, keepdim=True)).clamp(min=0)
    p = torch.cat([background, s], 1)
    return p / p.sum(1, keepdim=True).clamp(min=1e-6)


def appearance(x, g):
    """x: (B, 3, H, W) in [0, 1]."""
    b, dev = x.shape[0], x.device
    mix = torch.rand(b, 3, 3, generator=g, device=dev)
    mix = mix / mix.sum(2, keepdim=True)
    blend = torch.rand(b, 1, 1, generator=g, device=dev)
    m = (1 - blend) * torch.eye(3, device=dev) + blend * mix
    x = torch.einsum("bij,bjhw->bihw", m, x)
    gray = torch.rand(b, 1, 1, 1, generator=g, device=dev) < 0.2
    x = torch.where(gray, x.mean(1, keepdim=True).expand_as(x), x)
    gamma = torch.exp((torch.rand(b, 1, 1, 1, generator=g, device=dev) - 0.5) * 0.8)
    x = x.clamp(1e-4, 1) ** gamma
    x = x * (0.6 + 0.8 * torch.rand(b, 1, 1, 1, generator=g, device=dev)) \
        + (-0.15 + 0.3 * torch.rand(b, 1, 1, 1, generator=g, device=dev))
    blur = torch.rand(b, generator=g, device=dev) < 0.3
    if blur.any():
        k = torch.tensor([1., 2., 1.], device=dev)
        k = (k[:, None] * k[None, :] / 16).expand(3, 1, 3, 3)
        x = torch.where(blur[:, None, None, None], nn.functional.conv2d(x, k, padding=1, groups=3), x)
    noise = torch.rand(b, 1, 1, 1, generator=g, device=dev) * 0.06
    x = x + noise * torch.randn(x.shape, generator=g, device=dev)
    return x.clamp(0, 1)


def build(device):
    from transformers import SegformerForSemanticSegmentation
    net = SegformerForSemanticSegmentation.from_pretrained(MODEL, num_labels=4, ignore_mismatched_sizes=True)
    return net.to(device)


def forward(net, x):
    """x: (B, 3, 75, 140) in [0, 1] -> (B, 4, 75, 140) logits."""
    h, w = x.shape[-2:]
    x = nn.functional.interpolate(x, size=SIZE, mode="bilinear", align_corners=False)
    x = (x - MEAN.to(x.device)) / STD.to(x.device)
    logits = net(pixel_values=x).logits
    return nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


def train(folder, tracks, epochs, seed, device, label):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    rgb, seg = load(folder, tracks)
    rgb, seg = torch.as_tensor(rgb, device=device), torch.as_tensor(seg, device=device)
    net = build(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    n, batch = len(rgb), 32
    steps = epochs * (n // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=steps, pct_start=0.05)
    t0, step = time.time(), 0
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(n, generator=g, device=device)
        total = 0.
        for i in range(0, n - batch + 1, batch):
            idx = order[i:i + batch]
            x, y = rgb[idx].float() / 255, targets(seg[idx])
            flip = torch.rand(batch, generator=g, device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            y = torch.where(flip[:, None, None, None], y.flip(-1), y)
            x = appearance(x, g)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = forward(net, x)
            loss = -(y * torch.log_softmax(logits.float(), 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
            step += 1
        print(f"  [{label}] epoch {epoch + 1}/{epochs} loss {total / (n // batch):.4f} ({time.time() - t0:.0f} s)",
              flush=True)
    return net


@torch.inference_mode()
def predict(net, rgb, device, batch=128):
    net.eval()
    out = []
    for i in range(0, len(rgb), batch):
        x = torch.as_tensor(rgb[i:i + batch], device=device).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            p = torch.softmax(forward(net, x).float(), 1)
        out.append((p[:, 1:] * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def track_iou(pred, truth):
    """IoU of the track class, each mask taken where its share is at least one half."""
    p, t = pred[:, 0] >= 128, truth[:, 0] >= 128
    return float((p & t).sum() / max((p | t).sum(), 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CACHE / "data" / "seg_road")
    parser.add_argument("--out", type=Path, default=CACHE / "data" / "seg_road_pred")
    parser.add_argument("--models", type=Path, default=CACHE / "runs" / "seg_segmenter")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--held-out", nargs="+", default=HELD_OUT)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    available = sorted(p.stem for p in args.data.glob("*.npz"))
    held = [t for t in args.held_out if t in available]
    train_tracks = [t for t in available if t not in held]
    folds = [train_tracks[0::2], train_tracks[1::2]]
    args.out.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)
    iou = {}
    jobs = [("fold0", folds[0], folds[1]), ("fold1", folds[1], folds[0]), ("all", train_tracks, held)]
    for label, fit, apply in jobs:
        if all((args.out / f"{t}.npz").exists() for t in apply):
            print(f"[{label}] predictions exist, skipped", flush=True)
            continue
        print(f"[{label}] train on {fit}\n[{label}] predict {apply}", flush=True)
        net = train(args.data, fit, args.epochs, args.seed, device, label)
        if label == "all":
            torch.save(net.state_dict(), args.models / "segformer_b0_all.pt")
        for t in apply:
            z = np.load(args.data / f"{t}.npz")
            pred = predict(net, z["rgb"], device)
            np.savez_compressed(args.out / f"{t}.npz", seg=pred)
            iou[t] = {"track_iou": track_iou(pred, z["seg"]), "by": label, "held_out": t in held}
            print(f"  {t:22s} track IoU {iou[t]['track_iou']:.3f}", flush=True)
        del net
        torch.cuda.empty_cache()
    path = args.out / "iou.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(iou)
    path.write_text(json.dumps(old, indent=1))
    h = [old[t]["track_iou"] for t in held if t in old]
    c = [old[t]["track_iou"] for t in train_tracks if t in old]
    print(f"\nmean track IoU: held-out {np.mean(h):.3f} ({len(h)} tracks), cross-fitted training tracks "
          f"{np.mean(c):.3f} ({len(c)} tracks)")


if __name__ == "__main__":
    main()
