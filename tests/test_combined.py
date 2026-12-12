"""The pieces the contract's runs add to BTR (reward, replay, road labels, resuming), checked without the simulator."""
from collections import deque

import numpy as np
import pytest
import torch

from kartbridge.env.source import ProgressReward
from kartbridge.models.road_model import BATCH_SIZE, fit
from kartbridge.rl.learner import Learner, mirror
from kartbridge.rl.replay import NStep, Replay
from kartbridge.runtime import load_config, trim_episode_log

GAMMA = 0.5
FRAME = np.zeros((12, 75, 140), dtype=np.uint8)
SMALL_FRAME = np.zeros((3, 2, 2), dtype=np.uint8)


def state(step, distance):
    return {'lap': 0, 'finished': False, 'sim_time': step * 0.1, 'raw_distance': distance, 'speed': 20.,
            'position': [0., 0., distance], 'is_on_road': True}


@pytest.mark.parametrize('length', [300., 3000.])
def test_progress_paid_per_metre_does_not_depend_on_the_lap_length(length):
    reward = ProgressReward(length, 0.1, 5., reward_config=dict(
        progress_scale=100., progress_per_metre=0.1, time=0., success=0., failure=-10.))
    reward.update(state(0, 10.))
    total, _, _ = reward.update(state(1, 12.))
    assert total == pytest.approx(0.2)


@pytest.mark.parametrize('ratio, paid', [(0., 0.), (0.5, -0.05), (1., -0.1), (3., -0.1)])
def test_the_centering_term_grows_from_the_middle_of_the_road_to_its_edge(ratio, paid):
    reward = ProgressReward(1000., 0.1, 5., reward_config=dict(
        progress_scale=100., progress_per_metre=0.1, time=0., success=0., failure=-10., center=0.1))
    reward.update(state(0, 10.))
    _, _, details = reward.update({**state(1, 12.), 'center_ratio': ratio})
    assert details['reward_components']['center'] == pytest.approx(paid)


def test_a_completed_lap_that_does_not_end_the_value_still_bootstraps():
    nstep = NStep(3, GAMMA)
    # The training loop passes "ends the value" and "ends the episode" separately.
    rows = nstep.append(FRAME, 0, 1., FRAME, False, True, episode=1)
    assert len(rows) == 1 and rows[0][4] == pytest.approx(GAMMA)
    rows = nstep.append(FRAME, 0, 1., FRAME, True, True, episode=2)
    assert rows[0][4] == 0


def test_a_row_keeps_the_road_label_of_its_first_observation():
    nstep = NStep(2, GAMMA)
    first, second = np.full((5, 2), 1., dtype=np.float32), np.full((5, 2), 2., dtype=np.float32)
    replay = Replay(4, SMALL_FRAME.shape, 4, 0.2, points_shape=(5, 2))
    frames = [replay.add_frame(SMALL_FRAME, starts_episode=index == 0) for index in range(3)]
    assert nstep.append(frames[0], 0, 1., frames[1], False, False, 1, first) == []
    row, = nstep.append(frames[1], 0, 1., frames[2], False, False, 1, second)
    replay.append(row)
    assert (replay.arrays['points'][0] == first).all()


def drive(replay, episodes, steps, history=4):
    """Feed episodes of numbered frames, as the training loop does, and return the stacks the environment showed.

    One transition per step with a one-step return, so the transition added at a step is the step itself.
    """
    shown = []
    number = 0
    for _ in range(episodes):
        stack = deque([np.full(SMALL_FRAME.shape, number, dtype=np.uint8)] * history, maxlen=history)
        observation = np.concatenate(stack)
        frame = replay.add_frame(stack[-1], starts_episode=True)
        for _ in range(steps):
            number += 1
            stack.append(np.full(SMALL_FRAME.shape, number, dtype=np.uint8))
            next_observation = np.concatenate(stack)
            next_frame = replay.add_frame(stack[-1])
            replay.append((frame, 0, 0., next_frame, 0.5, False, 0, None))
            shown.append((observation, next_observation))
            observation, frame = next_observation, next_frame
        number += 1
    return shown


def test_sampled_observations_are_the_stacks_the_environment_showed():
    replay = Replay(64, SMALL_FRAME.shape, 4, 0.2)
    shown = drive(replay, episodes=3, steps=10)
    rows, batch = replay.sample(256, 1., np.random.default_rng(0))
    assert set(rows) == set(range(30))
    for row, observation, next_observation in zip(rows, batch['obs'], batch['next_obs']):
        assert (observation == shown[row][0]).all() and (next_observation == shown[row][1]).all()


def test_a_transition_is_no_longer_sampled_once_one_of_its_frames_has_been_replaced():
    replay = Replay(16, SMALL_FRAME.shape, 4, 0.2)
    shown = drive(replay, episodes=5, steps=9)
    rows, batch = replay.sample(512, 1., np.random.default_rng(0))
    # 50 frames went through a ring of 16. The transition in a slot is the latest one that was written there.
    latest = {number % 16: number for number in range(len(shown))}
    assert 0 < len(set(rows)) <= replay.size <= 16
    for row, observation, next_observation in zip(rows, batch['obs'], batch['next_obs']):
        assert (observation == shown[latest[row]][0]).all() and (next_observation == shown[latest[row]][1]).all()


def test_mirroring_changes_the_side_of_the_road_label():
    points = torch.tensor([[[3., 10.]], [[3., 10.]]])
    batch = {'obs': torch.zeros(2, 3, 1, 2), 'next_obs': torch.zeros(2, 3, 1, 2),
             'action': torch.tensor([0, 0]), 'points': points}
    mirror(batch, torch.tensor([True, False]), actions=5)
    assert batch['points'].tolist() == [[[-3., 10.]], [[3., 10.]]]


class OneBatch:
    """Stands in for the replay: random frames, and road labels with one row that is not finite."""

    def sample(self, batch_size, beta, rng):
        batch = {'obs': rng.integers(0, 255, (batch_size, *FRAME.shape), dtype=np.uint8),
                 'action': rng.integers(0, 5, batch_size), 'reward': np.ones(batch_size, dtype=np.float32),
                 'discount': np.full(batch_size, 0.9, dtype=np.float32),
                 'weight': np.ones(batch_size, dtype=np.float32),
                 'points': np.ones((batch_size, 5, 2), dtype=np.float32)}
        batch['points'][0, 0, 0] = np.nan
        batch['next_obs'] = batch['obs']
        return np.arange(batch_size), batch

    def update_priorities(self, rows, errors):
        pass


def test_a_road_model_is_not_spoiled_by_one_label_that_is_not_finite():
    config = load_config(device='cpu')
    frames = torch.randint(0, 255, (BATCH_SIZE + 1, *FRAME.shape), dtype=torch.uint8)
    points = torch.ones(BATCH_SIZE + 1, 5, 2)
    points[3, 0, 0] = float('nan')
    network, _ = fit(config, frames, points, [slice(0, BATCH_SIZE + 1)], [], epochs=1, seed=0)
    assert all(torch.isfinite(weight).all() for weight in network.parameters())


def test_the_road_head_learns_from_the_labels_and_skips_a_label_that_is_not_finite():
    config = load_config(device='cpu')
    config['training']['road_head'] = {'weight': 1.}
    learner = Learner(config)
    before = [weight.clone() for weight in learner.road_head.parameters()]
    metrics = learner.update(OneBatch(), np.random.default_rng(0))
    assert np.isfinite(metrics['road_loss'])
    after = list(learner.road_head.parameters())
    assert all(torch.isfinite(weight).all() for weight in after)
    assert any((new != old).any() for new, old in zip(after, before))


def test_a_resumed_run_keeps_the_complete_episodes_up_to_its_checkpoint(tmp_path):
    log = tmp_path / 'episodes.jsonl'
    rows = [b'{"env_steps": 100, "episode": 1}\n', b'{"env_steps": 200, "episode": 2}\n',
            b'{"env_steps": 300, "episode": 3}\n']
    # The machine went down while the fourth episode was written.
    log.write_bytes(b''.join(rows) + b'{"env_steps": 400, "epi' + bytes(64))
    assert trim_episode_log(log, 250) == 2
    assert log.read_bytes() == rows[0] + rows[1]
