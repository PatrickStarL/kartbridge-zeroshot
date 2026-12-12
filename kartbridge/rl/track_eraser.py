"""Linear erasure of the training track's identity from a trained encoder's features (LEACE, Belrose et al. 2023).

The alternative to the track adversary (kartbridge/track_adversary.py), whose confusion loss kept pushing the encoder
for the whole run and left a policy that steers straight on every frame. Here the encoder of a trained policy is
frozen, the eraser is fitted once on its features of the training tracks' logged frames, and only the Q head is
trained again, on the erased features:

    erase(x) = x - (x - mean) @ matrix.T

LEACE's matrix is the smallest change (in the whitened norm) after which no linear classifier names the training
track better than a constant one: it removes at most K - 1 directions of the feature space, K the number of tracks.
The control erases as many random directions of the same whitened space. A zero matrix erases nothing.

`network.feature_eraser` in a training config:

    feature_eraser:
      encoder: runs/offline/contract_detach_seed{seed}/policy.pt   # its encoder is copied in and frozen
      eraser: runs/offline/contract_detach_seed{seed}/eraser_leace.pt   # left out: frozen, nothing erased

`{seed}` is the run's seed. kartbridge/eval/track_identity.py fits and saves the erasers.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def fit_eraser(features, labels, classes, seed=None):
    """LEACE's projection; with `seed`, the same projection onto as many random whitened directions instead.

    Returns (mean, matrix, directions).
    """
    x = features.double()
    mean = x.mean(0)
    centred = x - mean
    values, vectors = torch.linalg.eigh(centred.T @ centred / len(x))
    keep = values > values.max() * 1e-6
    values, vectors = values[keep], vectors[:, keep]
    whiten = vectors @ torch.diag(values.rsqrt()) @ vectors.T
    unwhiten = vectors @ torch.diag(values.sqrt()) @ vectors.T
    targets = F.one_hot(labels, classes).double()
    cross = centred.T @ (targets - targets.mean(0)) / len(x)
    u, s, _ = torch.linalg.svd(whiten @ cross, full_matrices=False)
    u = u[:, s > s.max() * 1e-6]
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
        u = vectors @ torch.linalg.qr(torch.randn(vectors.shape[1], u.shape[1], generator=generator,
                                                  dtype=torch.float64)).Q
    return mean.float(), (unwhiten @ u @ u.T @ whiten).float(), int(u.shape[1])


class LinearEraser(nn.Module):
    """x - (x - mean) @ matrix.T, with fixed buffers; zeros erase nothing."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer('mean', torch.zeros(size))
        self.register_buffer('matrix', torch.zeros(size, size))

    def set(self, mean, matrix):
        self.mean.copy_(mean)
        self.matrix.copy_(matrix)

    def forward(self, features):
        return features - (features - self.mean) @ self.matrix.T


def freeze_encoder(network, settings, seed):
    """Copy a trained policy's encoder into `network`, freeze it, and load the eraser named in `settings`."""
    saved = torch.load(Path(settings['encoder'].format(seed=seed)), map_location='cpu', weights_only=True)
    encoder = {key[len('conv.'):]: value for key, value in saved['online'].items() if key.startswith('conv.')}
    network.conv.load_state_dict(encoder)
    network.conv.requires_grad_(False)
    if settings.get('eraser'):
        eraser = torch.load(Path(settings['eraser'].format(seed=seed)), map_location='cpu', weights_only=True)
        network.eraser.set(eraser['mean'], eraser['matrix'])
