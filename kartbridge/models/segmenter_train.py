"""Train the segmenter that predicts a frame's masks, on the masks the contract's collector wrote.

The masks are `kartbridge.env.seg_labels`: the road, the kart being driven, the other karts and the sky, four planes
of a frame. The segmenter learns five classes — the background that is none of them, then those four — and it trains
on the contract's frames and on nothing else, which is what section 5 of the contract asks of a derived channel.

An image of the training tracks is never read by a reader that trains on the masks of its own frames: the tracks are
split into folds, fold k is trained on the others, and the unseen tracks and the closed loop use a model trained on
all of them (`runs/seg/segformer_full.pt`).

uv run python -m kartbridge.models.segmenter_train --recipe configs/seg_contract.yaml --output runs/seg
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from ..contract import ROOT, load, log_path, tracks
from ..env.seg_labels import holds_road
from .segmenter import MEAN, MODEL, SIZE, STD

CLASSES = ('background',) + ('track', 'self', 'other', 'sky')
# A track's six logs with their masks are about 190 MB, and the collection about 48 GB, more than the memory. Training
# draws its batches from a pool of tracks held in memory and swaps one of them for another every few steps, so that a
# step reads nothing from the disk and every track still comes round: 6,000 steps swap 600 tracks, each about twice.
POOL_TRACKS = 24
SWAP_EVERY = 10
CACHE_TRACKS = POOL_TRACKS + 2


def from_planes(planes):
    """(n, 4, h, w) uint8 shares -> (n, 5, h, w) float32 shares, the background being what the four leave."""
    shares = planes.astype(np.float32) / 255
    background = np.clip(1 - shares.sum(1, keepdims=True), 0, 1)
    return np.concatenate([background, shares], 1)


def unusable(kinds, names, root=None):
    """The tracks whose masks lose the road their own log says the kart drove on (kartbridge.env.seg_labels.holds_road).

    Reads the masks and the road flag of every log once, and none of the frames, so that a track the depth buffer
    cannot label is known before the first batch. old-star-track and aquadromo are the two the contract names.
    """
    bad = set()
    for name in names:
        masks, on_road = [], []
        for kind in kinds:
            path = log_path(kind, name, root)
            if not path.exists():
                continue
            data = np.load(path)
            if 'seg' not in data.files:
                raise ValueError(f'{path}: no masks; collect the kind with seg: true')
            masks.append(data['seg'])
            on_road.append(data['on_road'])
        if masks and not holds_road(float((np.concatenate(masks)[:, 0].astype(np.float32) / 255).mean()),
                                    float(np.concatenate(on_road).mean())):
            bad.add(name)
    return bad


class Frames:
    """The frames of the kinds and the masks beside them, read a track at a time from the contract's logs.

    A kind whose log is not there yet is left out, so that the segmenter can be started while a collection is still
    running; the row counts of the kinds differ, and every kind weighs as many frames as it has.
    """

    def __init__(self, kinds, names, root=None):
        self.kinds = list(kinds)
        self.paths = {name: [log_path(kind, name, root) for kind in self.kinds] for name in names}
        self.names = [name for name in names if any(path.exists() for path in self.paths[name])]
        self.cache = OrderedDict()
        self.unusable = set()      # tracks never drawn; main leaves `unusable`'s out before it builds a Frames
        self.pool = []
        self.draws = 0

    def __len__(self):
        return len(self.names)

    def track(self, name):
        if name not in self.cache:
            frames, masks = [], []
            for path in self.paths[name]:
                if not path.exists():
                    continue
                data = np.load(path)
                if 'seg' not in data.files:
                    raise ValueError(f'{path}: no masks; collect the kind with seg: true')
                frames.append(data['frame'])
                masks.append(data['seg'])
            self.cache[name] = (np.concatenate(frames), np.concatenate(masks))
            while len(self.cache) > CACHE_TRACKS:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(name)
        return self.cache[name]

    def resident(self, generator):
        """The pool of tracks batches are drawn from: `POOL_TRACKS` at first, one swapped every `SWAP_EVERY` draws."""
        usable = [name for name in self.names if name not in self.unusable]
        if not usable:
            raise RuntimeError('every track drawn from has masks that lose the road')
        if not self.pool:
            order = torch.randperm(len(usable), generator=generator).tolist()
            self.pool = [usable[i] for i in order[:POOL_TRACKS]]
        self.draws += 1
        waiting = [name for name in usable if name not in self.pool]
        if self.draws % SWAP_EVERY == 0 and waiting:
            out = int(torch.randint(0, len(self.pool), (1,), generator=generator))
            self.pool[out] = waiting[int(torch.randint(0, len(waiting), (1,), generator=generator))]
        return self.pool

    def batch(self, size, generator, names=None):
        """(size, 3, h, w) frames in [0, 1] and their (size, 5, h, w) shares.

        Without `names`, every row comes from a track of the resident pool, drawn at random, and a row of that track
        at random; with `names`, from those tracks only (the scoring of a held-out track).
        """
        names = [name for name in (names or self.resident(generator)) if name not in self.unusable]
        picks = torch.randint(0, len(names), (size,), generator=generator).numpy()
        rgb, shares = [], []
        for index in np.unique(picks):
            frames, seg = self.track(names[index])
            rows = torch.randint(0, len(frames), (int((picks == index).sum()),), generator=generator).numpy()
            rgb.append(frames[rows].astype(np.float32) / 255)
            shares.append(from_planes(seg[rows]))
        return torch.from_numpy(np.concatenate(rgb)), torch.from_numpy(np.concatenate(shares))


def appearance(frames, generator):
    """Strong appearance augmentation, aimed at another game: colour mix, gray, gamma, gain and offset, blur, noise."""
    batch, device = frames.shape[0], frames.device
    weight = torch.rand(batch, 3, 3, generator=generator, device=device)
    weight = 0.7 * torch.softmax(weight, 2) + 0.3 * torch.eye(3, device=device)
    frames = torch.einsum('bchw,boc->bohw', frames, weight)
    gray = torch.rand(batch, 1, 1, 1, generator=generator, device=device) < 0.25
    frames = torch.where(gray, frames.mean(1, keepdim=True).expand_as(frames), frames)
    gamma = torch.exp((torch.rand(batch, 1, 1, 1, generator=generator, device=device) - 0.5) * 0.8)
    frames = frames.clamp(1e-4, 1) ** gamma
    frames = frames * (0.6 + 0.8 * torch.rand(batch, 1, 1, 1, generator=generator, device=device)) \
        + (-0.15 + 0.3 * torch.rand(batch, 1, 1, 1, generator=generator, device=device))
    noise = torch.rand(batch, 1, 1, 1, generator=generator, device=device) * 0.06
    return (frames + noise * torch.randn(frames.shape, generator=generator, device=device)).clamp(0, 1)


def build(device, classes=len(CLASSES)):
    """SegFormer-B0 from the Cityscapes weights, its head replaced by `classes` outputs."""
    from transformers import SegformerForSemanticSegmentation
    net = SegformerForSemanticSegmentation.from_pretrained(MODEL, num_labels=classes, ignore_mismatched_sizes=True)
    return net.to(device)


def logits(net, frames):
    """(n, 3, h, w) frames in [0, 1] -> (n, classes, h, w) logits at the frames' own size."""
    height, width = frames.shape[-2:]
    scaled = nn.functional.interpolate(frames, size=SIZE, mode='bilinear', align_corners=False)
    out = net(pixel_values=(scaled - MEAN.to(frames.device)) / STD.to(frames.device)).logits
    return nn.functional.interpolate(out, size=(height, width), mode='bilinear', align_corners=False)


def fit(net, frames, steps, batch, seed, device, lr=2e-4, log_every=200):
    """`steps` gradient steps over random batches of the tracks; returns the mean loss."""
    generator = torch.Generator(device='cpu').manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.05)
    # A T4 has no bfloat16 units; half precision there needs its loss scaled.
    cuda = device == 'cuda'
    half = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and half == torch.float16)
    started = time.time()
    losses = []
    for step in range(steps):
        rgb, shares = frames.batch(batch, generator)
        flip = (torch.rand(batch, generator=generator) < 0.5).to(device)
        rgb, shares = rgb.to(device), shares.to(device)
        rgb = torch.where(flip[:, None, None, None], rgb.flip(-1), rgb)
        shares = torch.where(flip[:, None, None, None], shares.flip(-1), shares)
        rgb = appearance(rgb, torch.Generator(device=device).manual_seed(seed + step))
        with torch.autocast('cuda', dtype=half, enabled=cuda):
            out = logits(net, rgb)
        # Soft targets, as the masks are shares: the cross entropy of the class shares of every pixel.
        loss = -(shares * torch.log_softmax(out.float(), 1)).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print(f'  step {step + 1}/{steps}: loss {np.mean(losses[-log_every:]):.4f}, '
                  f'{(time.time() - started) / (step + 1):.2f} s a step', flush=True)
    return float(np.mean(losses))


@torch.inference_mode()
def iou(net, frames, names, device, per_track=64):
    """Per class, the intersection over union of the frames at least half in that class, over the given tracks."""
    net.eval()
    intersection = np.zeros(len(CLASSES))
    union = np.zeros(len(CLASSES))
    for name in names:
        rgb, shares = frames.batch(per_track, torch.Generator().manual_seed(0), names=[name])
        predicted = torch.softmax(logits(net, rgb.to(device)).float(), 1).cpu().numpy() > 0.5
        truth = shares.numpy() > 0.5
        for index in range(len(CLASSES)):
            intersection[index] += (predicted[:, index] & truth[:, index]).sum()
            union[index] += (predicted[:, index] | truth[:, index]).sum()
    return {name: round(float(intersection[i] / max(union[i], 1)), 3) for i, name in enumerate(CLASSES)}


def shuffled(names, seed):
    order = list(names)
    np.random.default_rng(seed).shuffle(order)
    return order


def held_out(names, seed, folds):
    """The tracks each fold holds out: fold k trains on the others. A reader that trains on the masks of training
    tracks reads every track through the fold that held it out (kartbridge.models.derived)."""
    order = shuffled(names, seed)
    return [order[i::folds] for i in range(folds)]


def write_folds(output, seed, held):
    """`folds.json` beside the checkpoints: the checkpoint of each fold and the tracks it held out, which a reader
    names as its `cross_fit` (configs/road_mask.yaml)."""
    folds = [{'checkpoint': f'segformer_fold{fold}.pt', 'held_out': names} for fold, names in enumerate(held)]
    (output / 'folds.json').write_text(json.dumps({'seed': seed, 'folds': folds}, indent=1) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--recipe', type=Path, default=ROOT / 'configs/seg_contract.yaml')
    parser.add_argument('--output', type=Path, required=True, help='Where the fold checkpoints and the report go')
    parser.add_argument('--steps', type=int, help="Instead of the recipe's steps per model")
    parser.add_argument('--tracks', nargs='+', help='These training tracks instead of the recipe\'s split')
    parser.add_argument('--folds', type=int, default=None, help="Instead of the recipe's folds")
    parser.add_argument('--seed', type=int, default=831)
    args = parser.parse_args()
    import yaml

    recipe = yaml.safe_load(args.recipe.read_text())['segmenter']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    names = args.tracks or tracks(recipe['split'])
    # A track whose depth buffer holds no road is left out of every fold and out of the full model.
    left_out = sorted(unusable(recipe['kinds'], names))
    names = [name for name in names if name not in left_out]
    folds = args.folds or recipe['folds']
    if folds < 2:
        parser.error('a fold trains on the others, so there must be at least two')
    steps = args.steps or recipe['steps']
    print(f'{len(names)} tracks, {folds} folds, {steps} steps each, on {device}', flush=True)
    if left_out:
        print(f'masks that lose the road, left out: {", ".join(left_out)}', flush=True)
    report = {'recipe': {**recipe, 'steps': steps, 'folds': folds}, 'seed': args.seed, 'iou': {},
              'left_out': left_out}
    args.output.mkdir(parents=True, exist_ok=True)

    # One model per fold, each scored on the fold it did not train on.
    held = held_out(names, args.seed, folds)
    write_folds(args.output, args.seed, held)
    for fold in range(folds):
        training = [name for name in shuffled(names, args.seed) if name not in held[fold]]
        frames = Frames(recipe['kinds'], training)
        net = build(device)
        print(f'fold {fold}: {len(frames)} tracks, {len(held[fold])} held out', flush=True)
        fit(net, frames, steps, recipe['batch'], args.seed + fold, device)
        torch.save(net.state_dict(), args.output / f'segformer_fold{fold}.pt')
        scored = Frames(recipe['kinds'], held[fold])
        report['iou'][f'fold{fold}'] = iou(net, scored, scored.names, device)
        print(f'fold {fold}: {report["iou"][f"fold{fold}"]}', flush=True)

    # The model the unseen tracks and the closed loop use: every training track.
    every = Frames(recipe['kinds'], names)
    net = build(device)
    fit(net, every, steps, recipe['batch'], args.seed + folds, device)
    torch.save(net.state_dict(), args.output / 'segformer_full.pt')
    report['iou']['full_on_training_tracks'] = iou(net, every, every.names[:12], device)
    print('full: ' + json.dumps(report['iou']['full_on_training_tracks']), flush=True)
    (args.output / 'iou.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report['iou'], indent=1), flush=True)


if __name__ == '__main__':
    main()
