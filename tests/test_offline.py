"""How logged rows become the n-step transitions the BTR learner trains on, checked without the simulator."""
import numpy as np
import pytest
import torch

from kartbridge.data.logs import COMPLETED, FAILED, GOES_ON, REWARD_PARTS, TIME_LIMIT, Stacks, stack_rows
from kartbridge.rl.learner import mirror
from kartbridge.rl.offline import n_step, rewards

GAMMA = 0.5


def transitions(ended, valid=None, completion_is_terminal=True):
    reward = np.ones(len(ended), dtype=np.float32)
    valid = np.ones(len(ended), dtype=bool) if valid is None else np.array(valid)
    return n_step(reward, np.array(ended), valid, 3, GAMMA, completion_is_terminal)


def test_a_return_runs_three_rows_and_bootstraps_from_the_fourth_frame():
    returns, discounts, bootstrap_rows, usable = transitions([GOES_ON] * 5)
    assert usable[0] and returns[0] == pytest.approx(1 + GAMMA + GAMMA ** 2)
    assert discounts[0] == pytest.approx(GAMMA ** 3) and bootstrap_rows[0] == 3


def test_a_failure_ends_the_return_without_a_bootstrap_value():
    returns, discounts, _, usable = transitions([GOES_ON, FAILED, GOES_ON, GOES_ON, GOES_ON])
    assert usable[0] and returns[0] == pytest.approx(1 + GAMMA) and discounts[0] == 0
    assert usable[1] and returns[1] == pytest.approx(1) and discounts[1] == 0


def test_rows_that_need_a_frame_that_was_never_logged_are_not_sampled():
    # The frame after the last row and the frame after a time limit do not exist in the log.
    _, _, _, usable = transitions([GOES_ON, TIME_LIMIT, GOES_ON, GOES_ON, GOES_ON, GOES_ON])
    assert usable.tolist() == [False, False, True, False, False, False]


def test_a_completed_lap_is_terminal_only_when_the_design_says_so():
    ended = [GOES_ON, COMPLETED, GOES_ON, GOES_ON, GOES_ON, GOES_ON]
    _, discounts, _, usable = transitions(ended)
    assert usable[:2].tolist() == [True, True] and discounts[:2].tolist() == [0, 0]
    _, _, _, usable = transitions(ended, completion_is_terminal=False)
    assert usable[:2].tolist() == [False, False]


def test_an_invalid_row_cuts_the_return_and_is_bootstrapped_from():
    returns, discounts, bootstrap_rows, usable = transitions([GOES_ON] * 6, valid=[True, True, False, True, True, True])
    assert usable[0] and returns[0] == pytest.approx(1 + GAMMA)
    assert discounts[0] == pytest.approx(GAMMA ** 2) and bootstrap_rows[0] == 2
    assert not usable[2]


def test_progress_can_be_paid_per_metre_instead_of_per_lap_fraction():
    parts = np.zeros((1, len(REWARD_PARTS)), dtype=np.float32)
    parts[0, REWARD_PARTS.index('progress')] = 0.5      # half a percent of a lap
    parts[0, REWARD_PARTS.index('time')] = -0.01
    config = {'progress_scale': 100.}
    assert rewards(parts, 800., config, None)[0] == pytest.approx(0.49)
    assert rewards(parts, 800., config, 0.1)[0] == pytest.approx(0.5 / 100 * 800 * 0.1 - 0.01)


def test_mirroring_a_transition_flips_its_frames_and_its_steering():
    frames = torch.arange(2 * 3 * 2 * 4, dtype=torch.uint8).reshape(2, 3, 2, 4)
    batch = {'obs': frames.clone(), 'next_obs': frames.clone() + 100, 'action': torch.tensor([0, 3])}
    mirror(batch, torch.tensor([True, False]), actions=5)
    assert batch['action'].tolist() == [4, 3]
    assert torch.equal(batch['obs'][0], frames[0].flip(-1)) and torch.equal(batch['obs'][1], frames[1])
    assert torch.equal(batch['next_obs'][0], (frames[0] + 100).flip(-1))


def test_an_observation_is_rebuilt_from_single_frames_and_repeats_the_first_frame_of_its_episode():
    rows = stack_rows(np.array([0, 0, 0, 1, 1]), history=3)
    assert rows.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 2], [3, 3, 3], [3, 3, 4]]


def test_stacks_hold_single_frames_and_read_them_oldest_first():
    frames = torch.arange(5 * 3 * 2 * 2, dtype=torch.uint8).reshape(5, 3, 2, 2)
    stacks = Stacks(frames, torch.as_tensor(stack_rows(np.array([0, 0, 0, 1, 1]), history=3)))
    assert stacks.shape == (5, 9, 2, 2)
    assert torch.equal(stacks[torch.tensor([4])][0], torch.cat([frames[3], frames[3], frames[4]]))
    assert torch.equal(stacks[slice(1, 3)][1], torch.cat([frames[0], frames[1], frames[2]]))
