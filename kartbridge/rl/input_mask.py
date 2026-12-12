"""A fixed mask on the frames: some pixels are replaced by a fill, in training and at test time alike.

The background-masking arm of the track-erasure study (exploration branch qingyang/grl-offline, 2026-11-22): the
cells of the far background that the baseline's steering relied on most on the training tracks, filled with the mean
training frame. It is part of the observation, so the evaluation and the probes see it too.

`network.input_mask` in a config names a file with `keep` (1, 1, H, W) of 0 and 1 and `fill` (1, C, H, W) on the 0-255
scale of the frames (kartbridge/eval/track_identity.py mask writes one).
"""
import torch
from torch import nn


class InputMask(nn.Module):
    """observation * keep + fill * (1 - keep), on raw 0-255 frames; ones and zeros by default, which change nothing."""

    def __init__(self, channels, height, width):
        super().__init__()
        self.register_buffer('keep', torch.ones(1, 1, height, width))
        self.register_buffer('fill', torch.zeros(1, channels, height, width))

    def forward(self, observation):
        return observation * self.keep + self.fill * (1 - self.keep)
