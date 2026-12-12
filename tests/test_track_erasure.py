"""The track-erasure arms' pieces: the linear eraser, the track head and the fixed mask, checked without the simulator."""
import numpy as np
import torch

from kartbridge.rl.input_mask import InputMask
from kartbridge.rl.learner import Learner, PolicyOnly
from kartbridge.rl.track_eraser import LinearEraser, fit_eraser
from kartbridge.runtime import ROOT, load_config


def test_leace_leaves_every_track_with_the_same_mean_feature():
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(4).repeat_interleave(50)
    features = torch.randn(200, 6, generator=generator) + 3 * torch.nn.functional.one_hot(labels, 6).float()
    mean, matrix, directions = fit_eraser(features, labels, 4)
    eraser = LinearEraser(6)
    eraser.set(mean, matrix)
    erased = eraser(features)
    means = torch.stack([erased[labels == k].mean(0) for k in range(4)])
    assert directions == 3 and torch.allclose(means, means[0].expand_as(means), atol=1e-4)


def test_a_random_eraser_removes_as_many_directions_as_leace():
    generator = torch.Generator().manual_seed(1)
    labels = torch.arange(3).repeat_interleave(40)
    features = torch.randn(120, 5, generator=generator) + 2 * torch.nn.functional.one_hot(labels, 5).float()
    assert fit_eraser(features, labels, 3)[2] == fit_eraser(features, labels, 3, seed=0)[2]


def test_an_input_mask_replaces_the_masked_pixels_by_its_fill_and_keeps_the_rest():
    mask = InputMask(3, 2, 2)
    mask.keep.copy_(torch.tensor([[[[1., 0.], [1., 1.]]]]))
    mask.fill.fill_(7.)
    out = mask(torch.full((1, 3, 2, 2), 200.))
    assert out[0, :, 0, 1].tolist() == [7., 7., 7.] and (out[0, :, 1] == 200.).all()


class Batches:
    """Random transitions with a track for each, standing in for the offline testbed's Logged."""

    def __init__(self, config, seed=0):
        rng = np.random.default_rng(seed)
        source, size = config['source'], config['network']['batch_size']
        self.batch = {'obs': rng.integers(0, 255, (size, 3 * source['history'], source['height'], source['width']),
                                          dtype=np.uint8),
                      'action': rng.integers(0, 5, size), 'reward': rng.normal(size=size).astype(np.float32),
                      'discount': np.full(size, 0.9, np.float32), 'weight': np.ones(size, np.float32),
                      'points': rng.normal(size=(size, 5, 2)).astype(np.float32), 'track': rng.integers(0, 4, size)}
        self.batch['next_obs'] = self.batch['obs'].copy()

    def sample(self, batch_size, beta, rng):
        return np.arange(batch_size), dict(self.batch)

    def update_priorities(self, rows, errors):
        pass


def small_config(**training):
    config = load_config(ROOT / 'configs/offline_local_contract.yaml', 'cpu')
    config['training']['augment'] = []
    config['training'].update(training)
    return config


def test_a_watching_track_head_leaves_the_policy_update_as_it_was():
    weights = []
    for training in ({}, {'track_adversary': {'mode': 'detach', 'weight': 1.0, 'hidden': 16, 'ramp_updates': 10}}):
        torch.manual_seed(0)
        learner = Learner(small_config(**training))
        torch.manual_seed(1)
        metrics = learner.update(Batches(learner.config), np.random.default_rng(0))
        weights.append(torch.cat([p.detach().flatten() for p in learner.online.parameters()]))
    assert 'track_accuracy' in metrics and torch.equal(weights[0], weights[1])


def test_a_frozen_encoder_with_an_eraser_keeps_its_weights_and_a_saved_policy_carries_the_eraser(tmp_path):
    torch.manual_seed(0)
    trained = Learner(small_config())
    encoder_path = tmp_path / 'policy.pt'
    torch.save({'online': trained.online.state_dict()}, encoder_path)
    size = trained.online.conv_out_size
    torch.save({'mean': torch.ones(size), 'matrix': torch.eye(size) * 0.5}, tmp_path / 'eraser.pt')
    config = small_config()
    config['network']['feature_eraser'] = {'encoder': str(encoder_path), 'eraser': str(tmp_path / 'eraser.pt')}
    learner = Learner(config)
    before = [p.detach().clone() for p in learner.online.conv.parameters()]
    learner.update(Batches(config), np.random.default_rng(0))
    assert all(torch.equal(a, b) for a, b in zip(before, learner.online.conv.parameters()))
    policy = PolicyOnly(config, learner.online.state_dict())
    assert torch.equal(policy.network.eraser.matrix, torch.eye(size) * 0.5)
