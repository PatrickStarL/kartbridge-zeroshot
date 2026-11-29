"""Segmentation vs DINOv2 in STK 1.5 inside qilin's pipeline: segmenter, road models, closed loop with his teacher.

Run on the cloud machine from qilin's checkout (~/kb/qilin), in his environment with transformers added
(`uv pip install transformers==4.46.3`) and with `uv run --no-sync`, after cloud/collect_stk15.sh:

    P="uv run --no-sync python -u $HOME/kb/scripts/stk15_pipeline.py"
    $P seg-check  --segmenter ~/kb/weights/segformer_b0_real_addon_pv3.pt          # old-game segmenter, new frames
    $P seg-train  --init ~/kb/weights/segformer_b0_real_addon_pv3.pt               # fine-tune, cross-fitted masks
    $P road-train --kind pseg_mix --seed 831                                        # also rgb, dino, seg
    $P da                                                                           # Depth Anything depth, all frames
    $P road-train --kind dapseg_mix --seed 831                                      # also fusion_da (after seg-train)
    $P probe --road-model runs/kb/road/pseg_mix_seed831.pt --segmenter runs/kb/seg/segformer_full.pt \
        --odometry checkpoints/odometry_pose253_seed831.pt --track lighthouse --output runs/kb/eval/...json

Data (scripts/seg_collect_stk15.py): runs/data/seg_frames_train (his 253 training tracks) and
runs/data/seg_frames_unseen (his 30 unseen tracks); each log has his road_data arrays plus `seg`, the geometric
masks (track, kart, sky shares).

Everything that is his stays his:
  * road models: stk_algo.road_model.RoadNet, fit, score, save, split (first 85% of each track trains, the rest
    validates), 4-frame stacks (road_data.stack_rows), mirror augmentation, his colour mix for RGB inputs, BATCH_SIZE
    64, Adam 3e-4; only the frames given to it differ:
      rgb       his RGB frames (the baseline of his 1.1);
      dino      the same with his frozen DINOv2 ViT-S/14 encoder at input scale 2 (his 4.21/4.29 setting on 140x75);
      pseg_mix  segmenter masks: every training track twice, once with cross-fitted predicted masks and once with the
                geometric (true) masks (as his <track>__own copies); colour mix off;
      seg       geometric masks only: the ceiling of a perfect segmenter (offline only: the closed loop has no
                true masks without the patched camera, which his env does not use);
      fusion    FusionNet: his frozen DINOv2 on the RGB frames as in dino, the cross-fitted predicted masks beside it
                (6 channels per frame); colour mix on the RGB channels only.
      da        Depth Anything V2-Small depth alone, 1 channel per frame (the old game's weakest reader offline).
      dapseg_mix  Depth Anything V2-Small depth (the `da` command) and segmenter masks, 4 channels per frame, as
                pseg_mix (every training track once with predicted and once with true masks, the same depth in
                both); colour mix off. The old game's best input (scripts/seg_compare.py).
      fusion_da FusionNet with the Depth Anything depth beside DINOv2 instead of the masks (4 channels per frame).
  * closed loop: his stk_algo.evaluate panel and run_episode, his 600k teacher, his odometry for the speed (as his
    final 436/600), no off-road limit; the same as tools/run/teacher_probe.py except that for mask and fusion
    models every frame of the observation goes through the segmenter first. Road models of different inputs may be
    given together: every model's readings (and mirrored readings) are averaged with equal weight, as his
    RoadReader averages models of one input.
Segmenter (ours): SegFormer-B0 of scripts/seg_segmenter.py (4 classes, appearance augmentation), fine-tuned from the
old-game weights. seg-train cross-fits it in two folds over the training tracks so that the road model never trains
on masks of frames the segmenter saw, and trains a third on all of them for the unseen tracks and the closed loop.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg_segmenter import appearance, build, forward, targets  # noqa: E402

TRAIN = Path("runs/data/seg_frames_train")
UNSEEN = Path("runs/data/seg_frames_unseen")
OUT = Path("runs/kb")
PRED = OUT / "seg_pred"
DA = OUT / "da"


def dtype():
    # is_bf16_supported() is also true for emulated bf16, which made SegFormer ~8x slower on a T4 (sm 7.5).
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


SMOKE = False  # --smoke: 3 training tracks, 1 "unseen" one taken from them, tiny runs, output under runs/kb_smoke


# Fixed, as the folder grew while collecting; aquadromo has broken labels, to exercise the exclusion below.
SMOKE_TRACKS = ("a-race-in-the-sky", "a-tunnel_1", "altura-geohatia", "aquadromo")

# Tracks whose geometric masks are broken (scripts/seg_spotcheck_stk15.py, 2026-11-24: old-star-track and aquadromo
# have almost no track label, likely road surfaces that write no or a far depth): over this share of the on-road
# frames (the game's own flag) has under 2% track pixels, or has the ground just ahead of the kart unlabelled.
# They are left out wherever the masks are a target or an input (segmenter training and IoU, the true-mask copy of
# pseg_mix, the seg ceiling); the road points of every track are kept, so rgb, dino and pseg_mix read the same tracks.
LABEL_LIMITS = {"empty_on_road": 0.05, "ahead_missing": 0.2}


def label_checks(path):
    z = np.load(path)
    seg, on = z["seg"], z["on_road"].astype(bool)
    track = seg[:, 0].mean((1, 2)) / 255
    ahead = (seg[:, 0, 50:62, 50:90].astype(np.float32) + seg[:, 1, 50:62, 50:90]).mean((1, 2)) / 255
    n = max(int(on.sum()), 1)
    return {"empty_on_road": float(((track < 0.02) & on).sum() / n),
            "ahead_missing": float(((ahead < 0.5) & on).sum() / n)}


def bad_label_tracks(folder):
    """The tracks of `folder` past LABEL_LIMITS; the per-track numbers are kept in OUT/label_checks_<folder>.json."""
    cache = OUT / f"label_checks_{folder.name}.json"
    report = json.loads(cache.read_text()) if cache.exists() else {}
    missing = [t for t in tracks_in(folder) if t not in report]
    for t in missing:
        report[t] = label_checks(folder / f"{t}.npz")
    if missing:
        atomic_save(lambda f: f.write(json.dumps(report, indent=1).encode()), cache)
    return {t for t, r in report.items() if any(r[k] > v for k, v in LABEL_LIMITS.items())}


def tracks_in(folder):
    names = sorted(p.stem for p in folder.glob("*.npz"))
    return [n for n in names if n in SMOKE_TRACKS] if SMOKE else names


def unseen_order():
    if SMOKE:
        return tracks_in(UNSEEN)[-1:]
    held = json.loads(Path("configs/heldout_addons.json").read_text())["heldout_addons"]
    return [t for t in ["lighthouse", "hacienda", "zengarden", "snowtuxpeak", "scotland", "abyss"] + held
            if (UNSEEN / f"{t}.npz").exists()]


def atomic_save(write, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as file:
        write(file)
    os.replace(partial, path)


# ---------------------------------------------------------------------------------------------------- segmenter
def load_segmenter(path, device):
    net = build(device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return net.eval()


@torch.inference_mode()
def segment(net, frames, device, batch=128):
    """(N, 3, H, W) uint8 RGB -> (N, 3, H, W) uint8 shares of track, kart, sky."""
    net.eval()
    out = []
    for i in range(0, len(frames), batch):
        x = torch.as_tensor(frames[i:i + batch], device=device).float() / 255
        with torch.autocast("cuda", dtype=dtype(), enabled=device == "cuda"):
            p = torch.softmax(forward(net, x).float(), 1)
        out.append((p[:, 1:] * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def iou(pred, true):
    rows = {}
    for c, name in enumerate(("track", "kart", "sky")):
        p, t = pred[:, c] >= 128, true[:, c] >= 128
        rows[name] = float((p & t).sum() / max((p | t).sum(), 1))
    return rows


def seg_check(args):
    device = "cuda"
    net = load_segmenter(args.segmenter, device)
    report = {}
    for folder in (UNSEEN, TRAIN):
        for t in tracks_in(folder)[:args.limit]:
            z = np.load(folder / f"{t}.npz")
            report[f"{folder.name}/{t}"] = iou(segment(net, z["frame"], device), z["seg"])
            print(f"{folder.name:22s} {t:36s} " + "  ".join(f"{k} {v:.3f}" for k, v in report[f'{folder.name}/{t}'].items()),
                  flush=True)
    for part in (UNSEEN.name, TRAIN.name):
        rows = [v for k, v in report.items() if k.startswith(part)]
        if rows:
            print(f"mean {part}: " + "  ".join(f"{c} {np.mean([r[c] for r in rows]):.3f}" for c in rows[0]), flush=True)
    atomic_save(lambda f: f.write(json.dumps(report, indent=1).encode()), OUT / f"seg_check_{args.segmenter.stem}.json")


def train_segmenter(tracks, device, steps, seed, init, label):
    """One SegFormer-B0 on the frames of `tracks` (training folder), from `init`; the recipe of
    scripts/seg_segmenter_more.train (AdamW 2e-4, one-cycle, batch 32, mirror, appearance augmentation)."""
    rgb = torch.cat([torch.as_tensor(np.load(TRAIN / f"{t}.npz")["frame"]) for t in tracks])
    seg = torch.cat([torch.as_tensor(np.load(TRAIN / f"{t}.npz")["seg"]) for t in tracks])
    print(f"[{label}] {len(rgb)} frames from {len(tracks)} tracks", flush=True)
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    gc = torch.Generator().manual_seed(seed)
    net = build(device)
    if init is not None:
        net.load_state_dict(torch.load(init, map_location=device, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-4, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dtype() == torch.float16)
    t0, total = time.time(), 0.
    for step in range(steps):
        net.train()
        idx = torch.randint(0, len(rgb), (32,), generator=gc)
        x, y = rgb[idx].to(device).float() / 255, targets(seg[idx].to(device))
        flip = torch.rand(32, generator=g, device=device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        y = torch.where(flip[:, None, None, None], y.flip(-1), y)
        x = appearance(x, g)
        with torch.autocast("cuda", dtype=dtype()):
            logits = forward(net, x)
        loss = -(y * torch.log_softmax(logits.float(), 1)).sum(1).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        total += loss.item()
        if (step + 1) % 1000 == 0:
            print(f"  [{label}] step {step + 1}/{steps} loss {total / 1000:.4f} ({time.time() - t0:.0f} s)", flush=True)
            total = 0.
    return net


def seg_train(args):
    """Cross-fitted predicted masks for every training track, and a segmenter on all of them for the unseen ones."""
    device = "cuda"
    tracks = tracks_in(TRAIN)
    bad_train, bad_unseen = bad_label_tracks(TRAIN), bad_label_tracks(UNSEEN)
    print(f"broken labels, left out of segmenter training and IoU: train {sorted(bad_train)}, "
          f"unseen {sorted(bad_unseen)}", flush=True)
    folds = [tracks[0::2], tracks[1::2]]
    # Every track still gets predicted masks (pseg_mix reads them on all tracks); only fitting and scoring skip
    # the broken labels.
    jobs = [("fold0", folds[0], folds[1], TRAIN, bad_train), ("fold1", folds[1], folds[0], TRAIN, bad_train),
            ("full", tracks, unseen_order(), UNSEEN, bad_unseen)]
    for name, fit_on, predict_on, folder, bad in jobs:
        fit_on = [t for t in fit_on if t not in bad_train]
        todo = [t for t in predict_on if not (PRED / f"{t}.npz").exists()]
        model = OUT / "seg" / f"segformer_{name}.pt"
        if not todo and model.exists():
            continue
        if model.exists():
            net = load_segmenter(model, device)
        else:
            net = train_segmenter(fit_on, device, args.steps, args.seed, args.init, name)
            atomic_save(lambda f: torch.save(net.state_dict(), f), model)
        for t in todo:
            z = np.load(folder / f"{t}.npz")
            pred = segment(net, z["frame"], device)
            atomic_save(lambda f: np.savez(f, seg=pred), PRED / f"{t}.npz")
        scored = [t for t in predict_on if t not in bad]
        scores = {t: iou(np.load(PRED / f"{t}.npz")["seg"], np.load(folder / f"{t}.npz")["seg"]) for t in scored}
        mean = {c: float(np.mean([s[c] for s in scores.values()])) for c in ("track", "kart", "sky")} if scores else {}
        atomic_save(lambda f: f.write(json.dumps({"mean": mean, "tracks": scores,
                                                  "left_out_broken_labels": sorted(set(predict_on) & bad)},
                                                 indent=1).encode()), OUT / "seg" / f"iou_{name}.json")
        print(f"[{name}] masks of {len(predict_on)} tracks, IoU on {len(scored)} "
              + "  ".join(f"{k} {v:.3f}" for k, v in mean.items()), flush=True)
        del net
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ depth anything
DA_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthAnything:
    """(N, 3, H, W) uint8 RGB -> (N, 1, H, W) uint8 relative inverse depth (near is large), scaled per frame by its
    maximum: exactly scripts/seg_da_depth.py and seg_compare.depth_anything of the old game, on the stored frame."""

    def __init__(self, device="cuda"):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(DA_MODEL)
        self.model = AutoModelForDepthEstimation.from_pretrained(DA_MODEL).to(device, torch.float16).eval()

    @torch.inference_mode()
    def __call__(self, frames, batch=32):
        from PIL import Image
        height, width = frames.shape[-2:]
        out = []
        for i in range(0, len(frames), batch):
            images = [Image.fromarray(f.transpose(1, 2, 0)) for f in frames[i:i + batch]]
            px = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
            pred = self.model(pixel_values=px).predicted_depth
            pred = nn.functional.interpolate(pred[:, None].float(), size=(height, width), mode="bicubic",
                                             align_corners=False).clamp(min=0)
            pred = pred / pred.flatten(1).amax(1).clamp(min=1e-6)[:, None, None, None]
            out.append((pred.clamp(0, 1) * 255).round().byte().cpu().numpy())
        return np.concatenate(out)


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def da_depth(args):
    """Depth Anything depth of every stored frame (training and unseen tracks) into DA/<track>.npz, and per track the
    Spearman correlation with the renderer's depth on 50 frames (non-sky pixels) as a sanity check."""
    net = DepthAnything()
    report_path = DA / "spearman.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    t0 = time.time()
    for folder, names in ((UNSEEN, unseen_order()), (TRAIN, tracks_in(TRAIN))):
        for t in names:
            target = DA / f"{t}.npz"
            if target.exists() and t in report:
                continue
            z = np.load(folder / f"{t}.npz")
            depth = net(z["frame"])
            atomic_save(lambda f: np.savez(f, depth=depth), target)
            rho = []
            for i in np.linspace(0, len(depth) - 1, 50).round().astype(int):
                m = z["depth"][i] > 0
                if m.sum() > 100:
                    rho.append(np.corrcoef(rank(z["depth"][i][m].astype(float)),
                                           rank(depth[i, 0][m].astype(float)))[0, 1])
            report[t] = float(np.mean(rho)) if rho else None
            atomic_save(lambda f: f.write(json.dumps(report, indent=1).encode()), report_path)
            print(f"{folder.name:20s} {t:36s} spearman {report[t]} ({time.time() - t0:.0f} s)", flush=True)
    values = [v for v in report.values() if v is not None]
    print(f"mean Spearman vs renderer depth over {len(values)} tracks: {np.mean(values):.3f}", flush=True)


# --------------------------------------------------------------------------------------------------- road models
PART_CHANNELS = {"frame": 3, "seg": 3, "pred": 3, "da": 1}


def load_frames(folder, tracks, source, history, suffix=""):
    """His load_tracks for one kind of frame. `source` is one part or several joined by '+', stacked as channels in
    that order: 'frame' (RGB), 'seg' (geometric masks), 'pred' (predicted masks, PRED/<track>.npz), 'da' (Depth
    Anything depth, DA/<track>.npz). Returns frames (N, C, H, W), stack rows (N, history), points, on_road, rows per
    name."""
    from stk_algo.road_data import stack_rows
    parts = source.split("+")
    files = [np.load(folder / f"{t}.npz") for t in tracks]
    counts = [len(f["on_road"]) for f in files]
    channels = sum(PART_CHANNELS[p] for p in parts)
    frames = torch.empty((sum(counts), channels, *files[0]["frame"].shape[-2:]), dtype=torch.uint8)
    stacks, points, on_road, rows, start = [], [], [], {}, 0
    for t, f, n in zip(tracks, files, counts):
        rows[t + suffix] = slice(start, start + n)
        c = 0
        for p in parts:
            if p == "pred":
                array = np.load(PRED / f"{t}.npz")["seg"]
            elif p == "da":
                array = np.load(DA / f"{t}.npz")["depth"]
            else:
                array = f[p]
            assert len(array) == n and array.shape[1] == PART_CHANNELS[p], (t, p, array.shape)
            frames[start:start + n, c:c + PART_CHANNELS[p]] = torch.as_tensor(array)
            c += PART_CHANNELS[p]
        stacks.append(torch.as_tensor(stack_rows(f["episode"], history)) + start)
        points.append(torch.as_tensor(f["points"]))
        on_road.append(torch.as_tensor(f["on_road"]))
        start += n
    return frames, torch.cat(stacks), torch.cat(points), torch.cat(on_road), rows


def join(parts):
    """Several load_frames results as one, with rows and stack indices shifted."""
    frames, stacks, points, on_road, rows, start = [], [], [], [], {}, 0
    for f, s, p, o, r in parts:
        frames.append(f)
        stacks.append(s + start)
        points.append(p)
        on_road.append(o)
        rows.update({k: slice(v.start + start, v.stop + start) for k, v in r.items()})
        start += len(f)
    return torch.cat(frames), torch.cat(stacks), torch.cat(points), torch.cat(on_road), rows


SOURCES = {"rgb": (["frame"], "frame"), "dino": (["frame"], "frame"), "pseg_mix": (["pred", "seg"], "pred"),
           "seg": (["seg"], "seg"), "fusion": (["frame+pred"], "frame+pred"), "da": (["da"], "da"),
           "dapseg_mix": (["da+pred", "da+seg"], "da+pred"), "fusion_da": (["frame+da"], "frame+da")}
# What each kind reads besides (or instead of) the RGB frames, in the order of its channels; and FusionNet's extras.
READS = {"rgb": "frame", "dino": "frame", "pseg_mix": "pred", "seg": "pred", "fusion": "frame+pred",
         "da": "da", "dapseg_mix": "da+pred", "fusion_da": "frame+da"}
FUSION_EXTRA = {"fusion": 3, "fusion_da": 1}


class FusionNet(nn.Module):
    """His DINOv2 road model with the segmenter's masks beside it. Per frame of the stack 6 channels: R, G, B, track,
    kart, sky. DINOv2 reads the RGB frames as in his RoadNet (input_scale, patch grid); the masks, area-pooled to the
    same grid, go through a 3x3 convolution; both maps go together into his 1x1 convolution, 6x6 max pool and head.
    In training his colour mix is applied here, to the RGB channels only (his fit would mix the masks too)."""
    colour_seed = None  # set before his fit builds the network
    extra = 3  # channels per frame beside RGB: 3 masks (fusion) or 1 depth (fusion_da); set before his fit builds it

    def __init__(self, config, in_channels, extra=None):
        super().__init__()
        from stk_algo.road_model import DinoFrames, road_head
        network = config["network"]
        size = network["model_size"]
        self.extra = self.extra if extra is None else extra
        self.frames = in_channels // (3 + self.extra)
        self.input_scale = network.get("input_scale", 1.0)
        self.dino = DinoFrames(1)
        # Named `masks` for the checkpoints of fusion; with fusion_da it reads the depth.
        self.masks = nn.Sequential(nn.Conv2d(self.extra * self.frames, 64, 3, padding=1), nn.ReLU())
        self.mix = nn.Sequential(nn.Conv2d(self.frames * 384 + 64, 32 * size, 1), nn.ReLU(),
                                 nn.AdaptiveMaxPool2d((6, 6)), nn.ReLU())
        self.head = road_head(network)
        self.generator = None

    def dino_maps(self, rgb):
        """(n, 3, H, W) single frames, 0-255 -> (n, 384, rows, columns)."""
        images = rgb.float() / 255
        if self.input_scale != 1.0:
            images = nn.functional.interpolate(images, scale_factor=self.input_scale, mode="bilinear",
                                               align_corners=False)
        return self.dino.per_frame(images)

    def rest(self, maps, masks):
        """maps (B, frames * 384, rows, columns), masks (B, frames * extra, H, W) 0-255 -> points (B, 5, 2) / scale."""
        from stk_algo.geometry import LOOKAHEADS
        pooled = nn.functional.adaptive_avg_pool2d(masks.float() / 255, maps.shape[-2:])
        features = self.mix(torch.cat([maps, self.masks(pooled)], 1)).flatten(1)
        return self.head(features).reshape(-1, len(LOOKAHEADS), 2)

    def forward(self, observation):
        from stk_algo.road_model import color_mix
        batch, _, height, width = observation.shape
        frames = observation.reshape(batch, self.frames, 3 + self.extra, height, width)
        rgb = frames[:, :, :3].reshape(batch, 3 * self.frames, height, width)
        if self.training and self.colour_seed is not None:
            if self.generator is None:
                self.generator = torch.Generator(device=observation.device).manual_seed(self.colour_seed)
            rgb = color_mix(rgb, self.generator)
        maps = self.dino_maps(rgb.reshape(batch * self.frames, 3, height, width))
        maps = maps.reshape(batch, -1, *maps.shape[-2:])
        return self.rest(maps, frames[:, :, 3:].reshape(batch, self.extra * self.frames, height, width))


class FusionReader:
    """RoadReader's readings for FusionNet models: each frame's DINOv2 features are computed once and kept for the
    next decisions (as his reader does). The DINOv2 is frozen torch.hub weights, the same in every model, so the
    first model's serves all."""

    def __init__(self, paths, mirror, device="cuda:0"):
        from collections import OrderedDict
        from stk_algo.runtime import configure
        self.models, self.mirror, self.device, self.features = [], mirror, device, OrderedDict()
        for path in paths:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.config = configure(saved["config"], device)
            extra = FUSION_EXTRA[saved.get("kartbridge_input", "fusion")]
            network = FusionNet(self.config, (3 + extra) * self.config["source"]["history"], extra).to(device)
            network.load_state_dict(saved["road_model"])
            self.models.append(network.eval())

    def feature(self, frame):
        key = frame.tobytes()
        if key not in self.features:
            image = torch.as_tensor(frame[None], device=self.device)
            self.features[key] = self.models[0].dino_maps(image)
        self.features.move_to_end(key)
        while len(self.features) > 16:
            self.features.popitem(last=False)
        return self.features[key]

    @torch.inference_mode()
    def readings(self, observation, masks):
        from stk_algo.geometry import POINT_SCALE
        stacks = [(observation, masks, 1)]
        if self.mirror:
            stacks.append((observation[..., ::-1], masks[..., ::-1], -1))
        readings = []
        for rgb, mask, sign in stacks:
            frames = np.ascontiguousarray(rgb).reshape(-1, 3, *rgb.shape[-2:])
            maps = torch.cat([self.feature(f) for f in frames]).reshape(1, -1, *self.features[frames[0].tobytes()].shape[-2:])
            mask = torch.as_tensor(np.ascontiguousarray(mask)[None], device=self.device)
            for network in self.models:
                points = (network.rest(maps, mask) * POINT_SCALE)[0].cpu().numpy()
                points[:, 0] *= sign
                readings.append(points)
        return np.stack(readings)


class ChannelReader:
    """His RoadReader._own_readings for from-scratch road models of any channel count (his RoadPolicy assumes 3 per
    frame): dapseg_mix reads 4. The channel count is the first convolution's, taken from the weights."""

    def __init__(self, paths, mirror, device="cuda:0"):
        from torch.nn.utils import parametrize
        from stk_algo.road_model import RoadNet, load_weights
        from stk_algo.runtime import configure
        self.models, self.mirror, self.device = [], mirror, device
        for path in paths:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.config = configure(saved["config"], device)
            first = next(v for k, v in saved["road_model"].items() if v.ndim == 4)
            network = RoadNet(self.config, first.shape[1]).to(device)
            load_weights(network, saved["road_model"])
            network.eval()
            for module in list(network.modules()):
                if parametrize.is_parametrized(module, "weight"):
                    parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
            self.models.append(network)

    @torch.inference_mode()
    def readings(self, observation):
        from stk_algo.geometry import POINT_SCALE
        batch = np.stack([observation, observation[..., ::-1]]) if self.mirror else observation[None]
        x = torch.as_tensor(np.ascontiguousarray(batch), device=self.device)
        readings = []
        for network in self.models:
            points = (network(x) * POINT_SCALE).cpu().numpy()
            readings.append(points[0])
            if self.mirror:
                points[1, :, 0] *= -1
                readings.append(points[1])
        return np.stack(readings)


def road_train(args):
    import stk_algo.road_model as road_model
    from stk_algo.road_model import Stacks, fit, save, score, split
    from stk_algo.runtime import load_config
    config = load_config()
    history = config["source"]["history"]
    if args.kind in ("dino", "fusion", "fusion_da"):
        config["network"]["encoder"] = "dinov2_vits14"
        config["network"]["input_scale"] = 2.0
    device, steering = config["network"]["device"], config["source"]["steering"]
    train_sources, unseen_source = SOURCES[args.kind]
    tracks = tracks_in(TRAIN)
    bad = bad_label_tracks(TRAIN)
    # The true masks (source 'seg') only where they are not broken; RGB frames and predicted masks on every track.
    true_masks = lambda s: "seg" in s.split("+")  # noqa: E731
    parts = [load_frames(TRAIN, [t for t in tracks if not true_masks(s) or t not in bad], s, history,
                         "" if i == 0 else f"__{s}") for i, s in enumerate(train_sources)]
    frames, stacks, points, on_road, rows = join(parts)
    config["source"]["height"], config["source"]["width"] = frames.shape[-2:]
    print(f"[{args.kind} {args.seed}] {len(frames)} frames, {len(rows)} logs", flush=True)
    data = Stacks(frames, stacks)
    train_rows = [split(r)[0] for r in rows.values()]
    augment = "colormix" if args.kind in ("rgb", "dino", "fusion", "fusion_da") else "none"
    if args.kind in FUSION_EXTRA:
        # His fit builds RoadNet by its module-level name: the fusion network in its place, colour mix inside it.
        FusionNet.colour_seed = args.seed
        FusionNet.extra = FUSION_EXTRA[args.kind]
        road_model.RoadNet = FusionNet
        network, grad_steps = fit(config, data, points, train_rows, "none", True, args.epochs, args.seed)
    else:
        network, grad_steps = fit(config, data, points, train_rows, augment, True, args.epochs, args.seed)
    validation = torch.cat([torch.arange(split(r)[1].start, split(r)[1].stop) for r in rows.values()])
    report = {"kind": args.kind, "seed": args.seed, "epochs": args.epochs, "augment": augment,
              "train_logs": len(rows), "train_frames": int(sum(r.stop - r.start for r in train_rows)),
              "train_tracks_validation": score(network, data, points, on_road, validation, steering, device)}
    del data, frames, stacks
    report["left_out_broken_labels"] = sorted(bad) if any(map(true_masks, train_sources)) else []
    names = unseen_order()
    if unseen_source == "seg":
        # The seg ceiling reads true masks at test time too: not on unseen tracks whose labels are broken.
        bad_unseen = bad_label_tracks(UNSEEN)
        names = [t for t in names if t not in bad_unseen]
        report["unseen_left_out_broken_labels"] = sorted(bad_unseen)
    report["unseen"] = {}
    if names:
        uf, us, up, uo, ur = load_frames(UNSEEN, names, unseen_source, history)
        unseen = Stacks(uf, us)
        report["unseen"] = {t: score(network, unseen, up, uo, ur[t], steering, device) for t in names}
    path = OUT / "road" / f"{args.kind}_seed{args.seed}.pt"
    save(path, config, network, "rgb", report["train_frames"], grad_steps)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    saved["kartbridge_input"] = args.kind
    atomic_save(lambda f: torch.save(saved, f), path)
    path.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    if not report["unseen"]:
        print(f"[{args.kind} {args.seed}] no unseen track to score", flush=True)
        return
    mean = lambda k: np.mean([v["all_frames"][k] for v in report["unseen"].values()])  # noqa: E731
    print(f"[{args.kind} {args.seed}] unseen: aim error {mean('aim_lateral_mae_m'):.2f} m, same action "
          f"{mean('same_action'):.3f}, within one level {mean('action_within_one_level'):.3f}", flush=True)


# --------------------------------------------------------------------------------------------------- closed loop
def probe(args):
    """tools/run/teacher_probe.py for one track, with mask road models reading the segmenter's masks."""
    from stk_algo.evaluate import panel_conditions, run_episode, summarize
    from stk_algo.geometry import POINT_SCALE, SPEED_SCALE
    from stk_algo.learner import PolicyOnly
    from stk_algo.modular import RoadReader
    from stk_algo.odometry import load_odometry
    from stk_algo.road_data import shrink_observation
    from stk_algo.runtime import configure
    from stk_algo.source import SourceEnv
    saved = torch.load(args.teacher, map_location="cpu", weights_only=True)
    if saved["config"]["source"].get("geometry_history", 0):
        sys.exit("a teacher that reads a history is not supported here; use tools/run/teacher_probe.py")
    teacher = PolicyOnly(configure(saved["config"]), saved["online"])
    # Road models grouped by what they read (READS): RGB (rgb, dino), masks (pseg_mix, seg), depth + masks
    # (dapseg_mix), or RGB beside masks or depth (fusion, fusion_da).
    groups = {}
    for path in args.road_model:
        kind = torch.load(path, map_location="cpu", weights_only=True).get("kartbridge_input", "rgb")
        groups.setdefault(READS[kind], []).append(path)
    readers = {name: (FusionReader(paths, args.mirror) if name.startswith("frame+") else
                      RoadReader(paths, args.mirror) if name in ("frame", "pred") else
                      ChannelReader(paths, args.mirror))
               for name, paths in groups.items()}
    masks = any("pred" in name for name in groups)
    depth = any("da" in name.split("+") for name in groups)
    config = next(iter(readers.values())).config
    source = config["source"]
    source["brake"] = saved["config"]["source"].get("brake", False)
    source["offroad_seconds"] = None
    source["asset_root"] = str(args.asset_root.resolve())
    device = config["network"]["device"]
    odometry = None if args.odometry is None else load_odometry(args.odometry, device)
    if masks and args.segmenter is None:
        sys.exit("mask road models need --segmenter")
    segmenter = load_segmenter(args.segmenter, "cuda") if masks else None
    depth_net = DepthAnything() if depth else None
    # Each step only the newest of the 4 frames is new: the masks and depth of the others are kept, keyed by bytes.
    masks_of, depth_of = {}, {}

    def per_frame(cache, frames, keys, run):
        new = [i for i, k in enumerate(keys) if k not in cache]
        if new:
            for i, m in zip(new, run(frames[new])):
                cache[keys[i]] = m
        for k in list(cache)[:-16]:
            del cache[k]
        return [cache[k] for k in keys]

    def read_speed(observation, info):
        if odometry is None:
            return info["speed"]
        seen = observation
        if seen.shape[-1] != odometry.frame_size[0]:
            seen = shrink_observation(seen, *odometry.frame_size)
        return float(odometry.motion(torch.as_tensor(seen[None], device=device))[0, 3])

    def act(observation, info):
        speed = read_speed(observation, info)
        frames = observation.reshape(-1, 3, *observation.shape[-2:])
        keys = [f.tobytes() for f in frames]
        parts = {"frame": list(frames)}
        if masks:
            parts["pred"] = per_frame(masks_of, frames, keys, lambda f: segment(segmenter, f, "cuda"))
        if depth:
            parts["da"] = per_frame(depth_of, frames, keys, depth_net)

        def stack(names):  # frame by frame, the parts in the order the kind's channels have them
            return np.concatenate([np.concatenate([parts[n][i] for n in names]) for i in range(len(frames))])
        readings = []
        for name, reader in readers.items():
            if name.startswith("frame+"):
                readings.append(reader.readings(observation, stack(name.split("+")[1:])))
            elif name == "frame":
                readings.append(reader.readings(observation))
            else:
                readings.append(reader.readings(stack(name.split("+"))))
        # RoadReader.state on the mean of every reading.
        points = np.concatenate(readings).mean(axis=0)
        return teacher.action(np.append(points.ravel() / POINT_SCALE, speed / SPEED_SCALE).astype(np.float32))

    env = SourceEnv(source)
    conditions = panel_conditions(args.panel)[:args.max_starts]
    try:
        episodes = [{"control": "policy", **run_episode(env, source, args.track, c, act)} for c in conditions]
    finally:
        env.close()
    report = {"teacher": args.teacher.name, "road_model": [p.name for p in args.road_model], "masks": masks,
              "depth": DA_MODEL if depth else None,
              "segmenter": None if segmenter is None else args.segmenter.name, "mirror": args.mirror,
              "track": args.track, "panel": args.panel, "offroad_seconds": None,
              "speed": "simulator" if odometry is None else f"odometry {args.odometry.name}",
              "summary": {"policy": summarize(episodes, "policy")}, "episodes": episodes}
    atomic_save(lambda f: f.write((json.dumps(report, indent=2) + "\n").encode()), args.output)
    print(f"{args.track}: {json.dumps(report['summary'])}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("seg-check")
    p.add_argument("--segmenter", type=Path, required=True)
    p.add_argument("--limit", type=int, default=30, help="tracks per folder")
    p = sub.add_parser("seg-train")
    p.add_argument("--init", type=Path)
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--seed", type=int, default=0)
    sub.add_parser("da")
    p = sub.add_parser("road-train")
    p.add_argument("--kind", choices=list(SOURCES), required=True)
    p.add_argument("--seed", type=int, default=831)
    p.add_argument("--epochs", type=int, default=16)
    p = sub.add_parser("probe")
    p.add_argument("--teacher", type=Path, default=Path("checkpoints/btr_geometry_teacher_seed831_600k.pt"))
    p.add_argument("--road-model", type=Path, nargs="+", required=True)
    p.add_argument("--segmenter", type=Path)
    p.add_argument("--odometry", type=Path)
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--track", required=True)
    p.add_argument("--panel", choices=["validation", "test"], default="validation")
    p.add_argument("--asset-root", type=Path, default=Path("runs/data/addons/stk-1.5"))
    p.add_argument("--max-starts", type=int, default=20, help="fewer than the panel's 20 only to check the code")
    p.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="check the code on 3 tracks; output in runs/kb_smoke")
    args = parser.parse_args()
    if args.smoke:
        global SMOKE, OUT, PRED, UNSEEN, DA
        SMOKE, OUT, UNSEEN = True, Path("runs/kb_smoke"), TRAIN
        PRED, DA = OUT / "seg_pred", OUT / "da"
        for name in ("steps", "epochs"):
            if hasattr(args, name):
                setattr(args, name, 200 if name == "steps" else 1)
    {"seg-check": seg_check, "seg-train": seg_train, "da": da_depth, "road-train": road_train,
     "probe": probe}[args.command](args)


if __name__ == "__main__":
    main()
