"""Score a frozen policy on one track with the fixed 20-start protocol (docs/benchmark.md section 4).

The checkpoint is a BTR policy (`online`), a road model steering with the rule (`road_model`) or a student
(`student`); random steering and driving straight are the two references, scored from the same physical states.
The pipeline of road models and the teacher is scored by kartbridge.eval.pipeline, with the same starts.

uv run python -m kartbridge.eval.evaluate --checkpoint checkpoints/btr_rgb_seed831_1100k.pt --track snowtuxpeak
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..env.geometry import AIM_INDEX, road_ahead, steering_action
from ..env.pursuit import pursuit
from ..env.source import ProgressReward, SourceEnv, controls
from ..contract import load
from ..models.road_model import RoadPolicy
from ..rl.learner import PolicyOnly
from ..runtime import configure

# Lap fractions where control is handed to the evaluated controller. The two panels share no start.
PANEL_FRACTIONS = {'validation': (0.0, 0.2, 0.4, 0.6), 'test': (0.1, 0.3, 0.5, 0.7)}
PANEL_SEEDS = {'validation': 9000, 'test': 20000}
# (action, steps) applied just before the handover, so the five starts at one position differ.
PERTURBATIONS = ((0, 1), (1, 2), (2, 3), (3, 2), (4, 1))
STRAIGHT = 2


def evaluation_source(source, offroad_seconds, asset_root=None):
    """The environment of an evaluation: a policy's own source section with the contract's driving settings
    (configs/contract/evaluation.json) and off-road limit, whatever the policy was trained with. `offroad_seconds` is
    a number of seconds or 'none'."""
    driving = load('evaluation')['stk']['driving']
    for key in ('karts', 'conditions'):
        source.pop(key, None)
    source.update({key: value for key, value in driving.items() if key != 'about'})
    source['offroad_seconds'] = None if offroad_seconds == 'none' else float(offroad_seconds)
    if asset_root is not None:
        source['asset_root'] = str(asset_root.resolve())
    return source


def panel_conditions(panel):
    conditions = []
    for fraction in PANEL_FRACTIONS[panel]:
        for action, steps in PERTURBATIONS:
            index = len(conditions)
            conditions.append({'id': f'start{index:02d}', 'seed': PANEL_SEEDS[panel] + index,
                               'progress_fraction': fraction, 'perturb_action': action, 'perturb_steps': steps})
    return conditions


def prepare_start(env, source, track, condition):
    """Drive to the start with privileged pure pursuit, then restart scoring for one full lap."""
    observation, info = env.reset(seed=condition['seed'], options={'track': track, 'laps': 2})
    while info['lap'] < 0:
        observation, _, _, _, info = env.step(STRAIGHT)
    while info['raw_distance'] / env.track_length < condition['progress_fraction']:
        action, _ = pursuit(env, info, 8. + .3 * abs(info['speed']), 2.5)
        observation, _, _, _, info = env.step(action)
        if env.done:
            raise RuntimeError(f'Pure pursuit failed before the start: {track}, {condition}')
    for _ in range(condition['perturb_steps']):
        observation, _, _, _, info = env.step(condition['perturb_action'])
        if env.done:
            raise RuntimeError(f'The perturbation ended the episode: {track}, {condition}')
    # The engine runs two laps for room; success is one lap of progress counted from here.
    env.reward_state = ProgressReward(
        env.track_length, source['step_size'], source['stall_seconds'], laps=2,
        stall_progress_m=source['stall_progress_m'], reward_config=source['reward'],
        offroad_seconds=source['offroad_seconds'], progress_laps=1.)
    _, _, details = env.reward_state.update(info)
    info.update(details)
    env.scoring_start = info['decision_id']
    return observation, info


def run_episode(env, source, track, condition, act):
    """Score one start; act(observation, info) returns the action index."""
    observation, info = prepare_start(env, source, track, condition)
    handover = {key: info[key] for key in ('position', 'front', 'speed', 'raw_distance')}
    # With an action delay the last perturbation steps have not reached the kart at the handover: the starts at one
    # position can share their physical state and differ in the steering still on its way.
    handover['pending_steer'] = [float(control.steer) for control in env.pending]
    start_step = info['decision_id']
    action_counts = [0] * len(controls(source))
    while not env.done:
        action = act(observation, info)
        observation, _, _, _, info = env.step(action)
        action_counts[action] += 1
    return {'condition_id': condition['id'], 'steps': info['decision_id'] - start_step,
            'highest_progress': info['highest_progress'],
            'completed': info['end_reason'] == 'completed', 'end_reason': info['end_reason'],
            'action_counts': action_counts, 'handover_state': handover}


def controller(control, policy, env, source, rng, oracle_noise):
    if control == 'policy':
        return lambda observation, info: policy.action(observation)
    if control == 'random':
        return lambda observation, info: int(rng.integers(len(source['steering'])))
    if control == 'straight':
        return lambda observation, info: STRAIGHT

    def oracle(observation, info):
        # The true road ahead with the steering rule of the perception policy: its upper bound.
        lateral, forward = road_ahead(env, info)[AIM_INDEX]
        return steering_action((lateral + rng.normal(0., oracle_noise), forward), source['steering'])
    return oracle


def summarize(episodes, control):
    rows = [row for row in episodes if row['control'] == control]
    return {'episodes': len(rows), 'completed': sum(row['completed'] for row in rows),
            'completion_rate': float(np.mean([row['completed'] for row in rows])),
            'mean_highest_progress': float(np.mean([row['highest_progress'] for row in rows]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--track', required=True)
    parser.add_argument('--panel', choices=list(PANEL_FRACTIONS), default='validation')
    parser.add_argument('--controls', nargs='+', choices=['policy', 'random', 'straight', 'oracle'],
                        default=['policy', 'random', 'straight'])
    parser.add_argument('--oracle-noise', type=float, default=0.,
                        help='Std in metres of per-step noise on the oracle aim point')
    parser.add_argument('--offroad-seconds', default='none',
                        help='Seconds off the road that end an episode, or "none" for no limit (the main score)')
    parser.add_argument('--asset-root', type=Path, help='Game data folder, for add-on tracks; default: the built-in one')
    parser.add_argument('--device', default='auto', help='auto, cpu or cuda:0')
    parser.add_argument('--output', type=Path, help='Default: runs/eval/<checkpoint>_<track>_<panel>.json')
    args = parser.parse_args()
    output = args.output or Path(f'runs/eval/{args.checkpoint.stem}_{args.track}_{args.panel}.json')
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = configure(state['config'], args.device)
    source = evaluation_source(config['source'], args.offroad_seconds, args.asset_root)
    if 'road_model' in state:
        policy = RoadPolicy(config, state['road_model'])
    elif 'student' in state:
        from ..rl.distill import StudentPolicy
        policy = StudentPolicy(config, state['student'])
    else:
        policy = PolicyOnly(config, state['online'])
    conditions = panel_conditions(args.panel)
    episodes = []
    handover_states = {}
    env = SourceEnv(source)
    try:
        for control in args.controls:
            for condition in conditions:
                rng = np.random.default_rng(condition['seed'])
                act = controller(control, policy, env, source, rng, args.oracle_noise)
                row = {'control': control, **run_episode(env, source, args.track, condition, act)}
                # Every controller must take over from the same physical state.
                reference = handover_states.setdefault(condition['id'], row['handover_state'])
                for key in reference:
                    np.testing.assert_allclose(row['handover_state'][key], reference[key], rtol=0, atol=1e-5)
                episodes.append(row)
                print(json.dumps({key: row[key] for key in row if key != 'handover_state'}), flush=True)
    finally:
        env.close()
    starts = {tuple(start['position']) + tuple(start['front']) + tuple(start['pending_steer'])
              for start in handover_states.values()}
    assert len(starts) == len(conditions), 'The panel contains duplicated physical starts'
    report = {'checkpoint': args.checkpoint.name, 'env_steps': state['env_steps'], 'track': args.track,
              'panel': args.panel, 'offroad_seconds': source['offroad_seconds'], 'kart': source['kart'],
              'oracle_noise_m': args.oracle_noise, 'conditions': conditions,
              'summary': {control: summarize(episodes, control) for control in args.controls},
              'episodes': episodes}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary'], indent=2), flush=True)
    print(f'Report: {output}', flush=True)


if __name__ == '__main__':
    main()
