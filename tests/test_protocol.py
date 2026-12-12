"""The scoring rules of the protocol (docs/benchmark.md section 4), checked without the simulator."""
from pathlib import Path

import pytest
import yaml

from kartbridge.env.source import ProgressReward, controls
from kartbridge.eval.evaluate import PANEL_FRACTIONS, PERTURBATIONS, panel_conditions

SOURCE = yaml.safe_load((Path(__file__).parent.parent / 'configs/btr_rgb.yaml').read_text())['source']
STEP = SOURCE['step_size']
SPEED = 15.


def make_reward(length=1000., **overrides):
    arguments = dict(stall_seconds=SOURCE['stall_seconds'], stall_progress_m=SOURCE['stall_progress_m'],
                     reward_config=SOURCE['reward'], offroad_seconds=SOURCE['offroad_seconds'])
    arguments.update(overrides)
    return ProgressReward(length, STEP, **arguments)


def state(step, distance, on_road=True, lateral=0.):
    return {'lap': 0, 'finished': False, 'sim_time': step * STEP, 'raw_distance': distance, 'speed': SPEED,
            'position': [lateral, 0., distance], 'is_on_road': on_road}


def test_each_panel_has_twenty_distinct_starts():
    for panel, fractions in PANEL_FRACTIONS.items():
        conditions = panel_conditions(panel)
        assert len(conditions) == 20
        assert len({condition['id'] for condition in conditions}) == 20
        assert len({condition['seed'] for condition in conditions}) == 20
        for fraction in fractions:
            at_fraction = [(condition['perturb_action'], condition['perturb_steps'])
                           for condition in conditions if condition['progress_fraction'] == fraction]
            assert at_fraction == list(PERTURBATIONS)


def test_validation_and_test_panels_share_no_start_position():
    assert not set(PANEL_FRACTIONS['validation']) & set(PANEL_FRACTIONS['test'])


def test_on_road_progress_is_rewarded_by_lap_fraction():
    reward = make_reward()
    reward.update(state(0, 0.))
    value, terminated, details = reward.update(state(1, SPEED * STEP))
    assert not terminated
    assert details['valid_transition']
    assert details['progress'] == pytest.approx(SPEED * STEP / 1000.)
    assert value == pytest.approx(100. * SPEED * STEP / 1000. - 0.01)


def test_off_road_progress_earns_nothing_and_two_seconds_off_road_fails():
    reward = make_reward()
    reward.update(state(0, 0.))
    step = 0
    terminated = False
    while not terminated:
        step += 1
        value, terminated, details = reward.update(state(step, step * SPEED * STEP, on_road=False))
        if not terminated:
            assert value == pytest.approx(-0.01 - 0.2)
    assert details['end_reason'] == 'offroad'
    assert step * STEP == pytest.approx(SOURCE['offroad_seconds'] + STEP, abs=STEP)
    assert value == pytest.approx(-0.01 - 0.2 - 10.)


def test_without_an_off_road_limit_leaving_the_road_costs_reward_but_does_not_end_the_episode():
    # The main score from 2026-11-17 on: only standing still or a position jump ends an episode early.
    reward = make_reward(offroad_seconds=None)
    reward.update(state(0, 0.))
    for step in range(1, 101):
        value, terminated, _ = reward.update(state(step, step * SPEED * STEP, on_road=False))
        assert not terminated and value == pytest.approx(-0.01 - 0.2)


def test_returning_to_the_road_resets_the_off_road_clock():
    reward = make_reward()
    reward.update(state(0, 0.))
    for step in range(1, 100):
        on_road = step % 10 == 0
        _, terminated, _ = reward.update(state(step, step * SPEED * STEP, on_road=on_road))
        assert not terminated


def test_standing_still_fails_after_the_stall_limit():
    reward = make_reward()
    reward.update(state(0, 0.))
    step = 0
    terminated = False
    while not terminated:
        step += 1
        _, terminated, details = reward.update(state(step, 0.))
    assert details['end_reason'] == 'stalled'
    assert step * STEP == pytest.approx(SOURCE['stall_seconds'], abs=STEP)


def test_a_position_jump_fails_the_episode():
    reward = make_reward()
    reward.update(state(0, 0.))
    value, terminated, details = reward.update(state(1, 1.5, lateral=50.))
    assert terminated
    assert details['end_reason'] == 'teleport'
    assert value == pytest.approx(-0.01 - 10.)


def test_evaluation_succeeds_after_one_lap_of_progress_from_the_handover():
    reward = make_reward(length=100., laps=2, progress_laps=1.)
    reward.update(state(0, 40.))
    step = 0
    terminated = False
    while not terminated:
        step += 1
        value, terminated, details = reward.update(state(step, 40. + step * SPEED * STEP))
    assert details['end_reason'] == 'completed'
    assert details['progress'] >= 1.
    assert details['progress'] - SPEED * STEP / 100. < 1.
    assert value == pytest.approx(100. * SPEED * STEP / 100. - 0.01 + 10.)


def test_every_action_is_a_steering_level_at_full_throttle_and_none_brakes():
    assert controls(SOURCE) == [(steer, 1., False) for steer in [-1., -0.4, 0., 0.4, 1.]]


def test_every_policy_is_evaluated_with_the_contract_s_kart_limits_and_off_road_rule():
    from kartbridge.eval.evaluate import evaluation_source
    trained = {**SOURCE, 'kart': 'gnu_v07', 'stall_seconds': 2.0, 'horizon': 100, 'offroad_seconds': 5.0,
               'conditions': [{'weight': 1, 'opponents': 4}], 'karts': ['gnu'], 'action_delay': [0, 1, 2]}
    source = evaluation_source(dict(trained), 'none')
    assert (source['kart'], source['action_delay'], source['opponents']) == ('tux', 0, 0)
    assert (source['stall_seconds'], source['stall_progress_m'], source['horizon'], source['step_size']) == (5.0, 0.5, 3000, 0.1)
    assert source['offroad_seconds'] is None and 'conditions' not in source and 'karts' not in source
    assert evaluation_source(dict(trained), '2')['offroad_seconds'] == 2.0


def test_the_unseen_runner_keeps_its_own_options_and_passes_on_those_after_the_separator():
    from kartbridge.eval.unseen import split_arguments
    own, passed = split_arguments(['pipeline', '--split', 'test', '--output', 'out', '--', '--teacher', 't.pt', '--mirror'])
    assert own == ['pipeline', '--split', 'test', '--output', 'out']
    assert passed == ['--teacher', 't.pt', '--mirror']
    assert split_arguments(['policy', '--output', 'out']) == (['policy', '--output', 'out'], [])
