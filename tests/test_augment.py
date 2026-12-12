"""The contract's augmentations and online conditions, as every method applies them (kartbridge.data.augment)."""
import numpy as np
import pytest
import torch

from kartbridge.contract import online_conditions
from kartbridge.data.augment import AUGMENTATIONS, Augmentations
from kartbridge.env.source import draw_condition


def test_augmentations_run_in_the_contract_order_whatever_order_a_method_names_them_in():
    augmentations = Augmentations(list(reversed(AUGMENTATIONS)), np.random.default_rng(0), 75, 140, 'cpu')
    assert augmentations.names == list(AUGMENTATIONS)
    with pytest.raises(ValueError):
        Augmentations(['mirror', 'occlude'], np.random.default_rng(0), 75, 140, 'cpu')


def test_both_observations_of_a_transition_get_the_same_shift_colours_and_overlays():
    augmentations = Augmentations(AUGMENTATIONS, np.random.default_rng(0), 75, 140, 'cpu')
    observation = torch.randint(0, 256, (16, 12, 75, 140), dtype=torch.uint8)
    # As kartbridge.rl.learner does: one call on the two observations side by side in the channels.
    both = augmentations(torch.cat((observation, observation), dim=1), torch.Generator().manual_seed(0))
    first, second = both.chunk(2, dim=1)
    assert torch.equal(first, second)
    assert not torch.equal(first, observation.float())


def test_a_method_without_augmentations_sees_its_frames_unchanged():
    augmentations = Augmentations([], np.random.default_rng(0), 75, 140, 'cpu')
    frames = torch.randint(0, 256, (2, 12, 75, 140), dtype=torch.uint8)
    assert not augmentations.mirror and not augmentations.changes_images
    assert torch.equal(augmentations(frames, None), frames)


def test_episodes_draw_tux_karts_delays_and_opponents_in_the_shares_of_the_dataset():
    config = {'kart': 'tux', 'conditions': online_conditions()}
    rng = np.random.default_rng(0)
    drawn = [draw_condition(config, rng) for _ in range(20000)]
    tux_alone = np.mean([kart == 'tux' and delay == 0 and opponents == 0 for kart, delay, opponents in drawn])
    with_opponents = np.mean([opponents == 4 for _, _, opponents in drawn])
    # The training karts include tux, so a few of the other conditions' episodes also drive tux with no delay.
    assert tux_alone == pytest.approx(1400 / 2600, abs=0.02)
    assert with_opponents == pytest.approx(800 / 2600, abs=0.01)
    assert {delay for _, delay, _ in drawn} == {0, 1, 2}
    assert {opponents for _, _, opponents in drawn} == {0, 4}


def test_without_conditions_an_episode_drives_the_config_itself():
    assert draw_condition({'kart': 'tux'}, np.random.default_rng(0)) == ('tux', 0, 0)
    kart, delay, opponents = draw_condition({'kart': 'tux', 'karts': ['gnu'], 'action_delay': [2], 'opponents': 4},
                                            np.random.default_rng(0))
    assert (kart, delay, opponents) == ('gnu', 2, 4)
