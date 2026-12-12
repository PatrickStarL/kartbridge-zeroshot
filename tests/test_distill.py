"""What the student of kartbridge.rl.distill learns from, checked without the simulator."""
from collections import deque

import numpy as np
import torch

from kartbridge.rl.distill import LabelledFrames, mirror_labels

FRAME = np.zeros((3, 2, 2), dtype=np.uint8)


def test_a_sample_is_the_stack_the_environment_showed_with_the_labels_of_its_last_frame():
    labelled = LabelledFrames(16, FRAME.shape, 4, 5)
    shown, number = [], 0
    for _ in range(4):
        stack = deque([np.full(FRAME.shape, number, dtype=np.uint8)] * 4, maxlen=4)
        labelled.add(stack[-1], True, np.full(5, number, dtype=np.float32), np.zeros((5, 2)))
        shown.append(np.concatenate(stack))
        for _ in range(6):
            number += 1
            stack.append(np.full(FRAME.shape, number, dtype=np.uint8))
            labelled.add(stack[-1], False, np.full(5, number, dtype=np.float32), np.zeros((5, 2)))
            shown.append(np.concatenate(stack))
        number += 1
    observations, targets, _ = labelled.sample(256, np.random.default_rng(0))
    for observation, target in zip(observations, targets):
        newest = int(observation[-1, 0, 0])
        assert target[0] == newest
        assert (observation == shown[newest]).all()
    # 28 frames went through a ring of 16: only stacks whose four frames are all still kept are drawn.
    assert targets[:, 0].min() >= 28 - 16 + 3


def test_mirroring_reverses_the_steering_distribution_and_the_side_of_the_road():
    frames = torch.zeros(2, 3, 1, 2)
    targets = torch.tensor([[0.7, 0.2, 0.1, 0., 0.], [0.7, 0.2, 0.1, 0., 0.]])
    points = torch.tensor([[[3., 10.]], [[3., 10.]]])
    _, targets, points = mirror_labels(frames, targets, points, torch.tensor([True, False]))
    assert torch.allclose(targets[0], torch.tensor([0., 0., 0.1, 0.2, 0.7])) and targets[1, 0] == targets[0, 4]
    assert points.tolist() == [[[-3., 10.]], [[3., 10.]]]
