"""Planes a frozen model computes from the frames a road model reads, beside them: the road mask of a segmenter.

A derived channel is the reader's own input, not another kind of frames. The observation stays the contract's four
RGB frames (docs/benchmark.md section 5); the frozen model that computes the planes reads those same frames and trains
on nothing outside the contract. A recipe names one (`derived` in configs/road_*.yaml) and the checkpoint carries it,
so an evaluation needs no path of its own.

uv run python -m kartbridge.models.road_model --recipe configs/road_mask.yaml --seed 831 \
    --output runs/road_models/mask/seed831.pt
"""
import json
from pathlib import Path

import torch
from torch import nn

from ..contract import ROOT

# The planes a kind adds per frame, and the module that computes them; a kind not named here is refused.
CHANNELS = {'masks': 4}
CHUNK = 256     # frames through the frozen model at once


def _checkpoint(spec):
    """A checkpoint named relative to the repository, so that a recipe reads the same from any folder."""
    path = Path(spec['checkpoint'])
    return path if path.is_absolute() else ROOT / path


def _masks(spec):
    """A segmenter checkpoint of our own, or the off-the-shelf model the spec names (`model`)."""
    from .segmenter import MODEL, FrozenMasks, SegMasks
    if spec.get('checkpoint'):
        return SegMasks(_checkpoint(spec))
    return FrozenMasks(spec.get('model', MODEL))


BACKENDS = {'masks': _masks}


class Derived(nn.Module):
    """A stack of frames and the planes a frozen model computes from them, side by side in the channels.

    Frames come in as a stack of `history` RGB frames in [0, 255] (uint8, or float once an augmentation ran) and come
    out with `channels` more planes per frame, in the same scale, so that a road model scales the two alike. With
    `rgb: false` in the spec only the planes come out: the reader sees the frames through the frozen model alone.
    """

    def __init__(self, spec, cross_fit=False):
        super().__init__()
        self.kind = spec['kind']
        if self.kind not in CHANNELS:
            raise ValueError(f"not a derived channel: {self.kind!r}; the kinds are {sorted(CHANNELS)}")
        self.channels = CHANNELS[self.kind]
        self.rgb = spec.get('rgb', True)
        self.model = BACKENDS[self.kind](spec)
        # Cross-fitting (training only): a training track's planes come from the fold model that never saw it, as
        # an unseen track's come from `model`, which saw every training track.
        self.folds = nn.ModuleList()
        self.fold_of_track = {}
        if cross_fit and spec.get('cross_fit'):
            if not spec.get('checkpoint'):
                raise ValueError('cross_fit names fold checkpoints of our own segmenter, so it needs `checkpoint`')
            folds_file = _checkpoint({'checkpoint': spec['cross_fit']})
            for index, fold in enumerate(json.loads(folds_file.read_text())['folds']):
                self.folds.append(BACKENDS[self.kind]({**spec, 'checkpoint': folds_file.parent / fold['checkpoint']}))
                self.fold_of_track.update({track: index for track in fold['held_out']})
        for model in (self.model, *self.folds):
            model.requires_grad_(False)
            model.eval()

    def train(self, mode=True):
        super().train(mode)
        for model in (self.model, *self.folds):
            model.eval()
        return self

    def fold(self, track):
        """The fold model that reads this track's frames, -1 for `model` (a track no fold held out)."""
        return self.fold_of_track.get(track, -1)

    def forward(self, stack, folds=None):
        """(n, 3 * history, H, W) -> (n, (3 + channels) * history, H, W) in [0, 255], or (n, channels * history,
        H, W) without the frames (`rgb: false`). `folds` gives each stack's fold model (Derived.fold); without it
        every stack goes through `model`."""
        planes = torch.empty((stack.shape[0], self.channels * (stack.shape[1] // 3), *stack.shape[-2:]),
                             device=stack.device)
        groups = [(-1, slice(None))] if folds is None else [(int(f), folds == f) for f in folds.unique()]
        for fold, rows in groups:
            model = self.model if fold < 0 else self.folds[fold]
            frames = stack[rows].float().reshape(-1, 3, *stack.shape[-2:])
            planes[rows] = self.planes(frames, model).reshape(-1, planes.shape[1], *stack.shape[-2:])
        return torch.cat([stack.float(), planes], 1) if self.rgb else planes

    @torch.no_grad()
    def planes(self, frames, model=None):
        """(n, 3, H, W) in [0, 255] -> (n, channels, H, W) in [0, 255], CHUNK frames at a time.

        A segmenter scales a frame up to 288x160, so a scoring batch of 256 stacks (1024 frames) in one call needs
        more than a T4's 15 GB.
        """
        model = model or self.model
        return torch.cat([(model(part / 255).clamp(0, 1) * 255).float() for part in frames.split(CHUNK)])

    def width(self, observation_channels):
        """How many planes a stack of that many planes comes out with: the reader's input channels."""
        planes = self.channels * (observation_channels // 3)
        return observation_channels + planes if self.rgb else planes


def build(spec, device=None, cross_fit=False):
    """The derived channel a recipe asks for, or None; `derived` in configs/road_*.yaml is a kind and a checkpoint.
    With `cross_fit` (the training of a road model) the fold models of the spec's `cross_fit` are loaded too; a
    policy and the closed loop never load them."""
    if not spec:
        return None
    return Derived(spec, cross_fit).to(device or 'cpu')
