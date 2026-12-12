"""A derived channel: planes a frozen model computes from the frames, read beside them (docs/benchmark.md section 5)."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from kartbridge.models import derived
from kartbridge.models.road_model import RoadNet, RoadPolicy
from kartbridge.runtime import load_config

ROOT = Path(__file__).resolve().parent.parent


class MeanMasks(nn.Module):
    """A stand-in segmenter: each frame's mean colour as its four planes, so that the test knows what to expect."""

    def forward(self, frames):
        return frames.mean(1, keepdim=True).expand(-1, 4, -1, -1)


@pytest.fixture
def masks(monkeypatch):
    monkeypatch.setitem(derived.BACKENDS, 'masks', lambda spec: MeanMasks())


def recipe_config(device='cpu', **source):
    config = load_config(device=device)
    config['network']['device'] = device
    config.update({'derived': None})
    config['source'].update(source)
    return config


def test_the_planes_are_appended_per_frame_beside_the_frames(masks):
    stack = torch.randint(0, 256, (2, 12, 75, 140), dtype=torch.uint8)
    channel = derived.Derived({'kind': 'masks', 'checkpoint': 'unused'})
    read = channel(stack)
    assert read.shape == (2, 28, 75, 140)
    assert torch.equal(read[:, :12], stack.float())
    # The four planes of each frame are that frame's mean colour, in the frames' own scale.
    per_frame = stack.float().reshape(2, 4, 3, 75, 140).mean(2, keepdim=True).expand(-1, -1, 4, -1, -1)
    assert torch.allclose(read[:, 12:].reshape(2, 4, 4, 75, 140), per_frame)


def test_a_stack_the_augmentations_left_as_float_is_read_too(masks):
    stack = torch.rand(1, 12, 75, 140) * 255
    read = derived.Derived({'kind': 'masks', 'checkpoint': 'unused'})(stack)
    assert read.shape == (1, 28, 75, 140)
    assert torch.allclose(read[:, :12], stack)


def test_without_rgb_only_the_planes_come_out_and_the_reader_takes_that_many(masks):
    spec = {'kind': 'masks', 'checkpoint': 'unused', 'rgb': False}
    stack = torch.randint(0, 256, (2, 12, 75, 140), dtype=torch.uint8)
    channel = derived.Derived(spec)
    read = channel(stack)
    assert channel.width(12) == 16 and read.shape == (2, 16, 75, 140)
    per_frame = stack.float().reshape(2, 4, 3, 75, 140).mean(2, keepdim=True).expand(-1, -1, 4, -1, -1)
    assert torch.allclose(read.reshape(2, 4, 4, 75, 140), per_frame)
    assert derived.Derived({'kind': 'masks', 'checkpoint': 'unused'}).width(12) == 28
    config = recipe_config(derived=spec)
    policy = RoadPolicy(config, RoadNet(config, 16).state_dict())
    assert policy.points(np.zeros((12, 75, 140), np.uint8)).shape == (1, 5, 2)


def test_the_masks_only_recipe_is_the_mask_recipe_without_the_frames():
    mask = yaml.safe_load((ROOT / 'configs/road_mask.yaml').read_text())['road_model']
    only = yaml.safe_load((ROOT / 'configs/road_seg_only.yaml').read_text())['road_model']
    assert only['derived'] == {**mask['derived'], 'rgb': False}
    assert {k: v for k, v in only.items() if k != 'derived'} == {k: v for k, v in mask.items() if k != 'derived'}


def test_a_kind_the_code_does_not_compute_is_refused(masks):
    with pytest.raises(ValueError):
        derived.Derived({'kind': 'normals', 'checkpoint': 'unused'})


def test_a_dinov2_encoder_refuses_a_derived_channel(masks):
    config = recipe_config(derived={'kind': 'masks', 'checkpoint': 'unused'})
    config['network']['encoder'] = 'dinov2_vits14'
    with pytest.raises(ValueError):
        RoadNet(config, 28)


def test_the_policy_reads_the_derived_planes_beside_the_frames(masks):
    config = recipe_config(derived={'kind': 'masks', 'checkpoint': 'unused'})
    network = RoadNet(config, 28)
    policy = RoadPolicy(config, network.state_dict())
    assert policy.derived is not None
    points = policy.points(np.zeros((12, 75, 140), np.uint8))
    assert points.shape == (1, 5, 2)


def test_the_recipe_that_trains_on_masks_names_a_derived_channel_of_the_code():
    recipe = yaml.safe_load((ROOT / 'configs/road_mask.yaml').read_text())['road_model']
    spec = recipe['derived']
    assert spec['kind'] in derived.CHANNELS
    assert recipe['encoder'] != 'dinov2_vits14'
    # The segmenter is either an off-the-shelf model or one of our checkpoints, named relative to the repository.
    assert bool(spec.get('model')) != bool(spec.get('checkpoint'))
    if spec.get('checkpoint'):
        assert not Path(spec['checkpoint']).is_absolute()


class ConstantMasks(nn.Module):
    """A stand-in segmenter whose planes all hold one value, so that a test sees which model read a frame."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, frames):
        return torch.full((frames.shape[0], 4, *frames.shape[-2:]), self.value)


def test_cross_fitting_reads_each_track_through_the_fold_that_held_it_out(monkeypatch, tmp_path):
    values = {'full.pt': 0.0, 'fold0.pt': 0.25, 'fold1.pt': 0.5}
    monkeypatch.setitem(derived.BACKENDS, 'masks', lambda spec: ConstantMasks(values[Path(spec['checkpoint']).name]))
    (tmp_path / 'folds.json').write_text(json.dumps({'seed': 831, 'folds': [
        {'checkpoint': 'fold0.pt', 'held_out': ['a']}, {'checkpoint': 'fold1.pt', 'held_out': ['b']}]}))
    spec = {'kind': 'masks', 'checkpoint': str(tmp_path / 'full.pt'), 'cross_fit': str(tmp_path / 'folds.json')}
    channel = derived.build(spec, cross_fit=True)
    assert [channel.fold(track) for track in ('a', 'b', 'c')] == [0, 1, -1]
    stack = torch.zeros(3, 12, 75, 140, dtype=torch.uint8)
    read = channel(stack, torch.tensor([1, -1, 0], dtype=torch.int8))
    assert read[:, 12:].flatten(1).unique(dim=1).flatten().tolist() == [127.5, 0.0, 63.75]
    # Without folds (the heldout tracks, the closed loop) every stack goes through the full model.
    assert channel(stack)[:, 12:].max() == 0
    # A policy never loads the fold models.
    assert len(derived.build(spec).folds) == 0


def test_the_frozen_planes_are_the_classes_of_each_group():
    from kartbridge.models.segmenter import FrozenMasks
    frozen = FrozenMasks.__new__(FrozenMasks)
    nn.Module.__init__(frozen)
    frozen.classes = {'road': [0, 1], 'vehicle': [2], 'sky': [3]}
    probabilities = torch.zeros(1, 4, 2, 2)
    probabilities[0, 0], probabilities[0, 1], probabilities[0, 3] = 0.6, 0.4, 1.0
    shares = frozen.shares(probabilities)
    assert torch.allclose(shares[0, 0], torch.ones(2, 2))       # road + sidewalk
    assert torch.allclose(shares[0, 1], torch.zeros(2, 2))      # no vehicle in the frame
    assert torch.allclose(shares[0, 2], torch.ones(2, 2))       # sky
