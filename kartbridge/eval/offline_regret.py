"""Score road models and students offline on logged frames: how well they read the road, and what their steering costs.

The reference on every frame is the teacher's Q on the true road. A student's steering choice, or the teacher's
choice on a road model's predicted road (the pipeline), is scored by its regret under that Q, max Q - Q(choice), and
by how often it is the teacher's choice. A student is scored a second time with the teacher steering on the
student's own road head. With --ensemble, the mean of all the road models' roads is scored as one more model. Driving
straight is scored the same way, for scale. The road read is scored at each lookahead by R^2 and by two regression
slopes of the lateral coordinate: prediction on truth, which is below 1 whenever R^2 is, and truth on prediction,
which is 1 when the predictions are calibrated and above 1 when they are shrunk toward the middle. On-road rows only.

The logs do not keep the speed; the teacher reads the along-track speed of the step into each frame, from the
logged progress reward.

Three groups of frames: the six built-in unseen tracks (every frame), the 24 unseen add-on tracks and 60 of the 253
training tracks (the last 15% of each log, the validation part of a training log). Run it on the rule's frames
(the kind rule, the default) and on the pipeline's own frames (--data runs/data/contract/own): an offline gain on the
rule's frames does not always survive the closed loop, and the pipeline's own frames follow it more closely.

uv run python -m kartbridge.eval.offline_regret --road-models checkpoints/road_rgb253_combined_seed83{1,2,3,4}.pt \
    --ensemble --output runs/studies/offline_regret/baseline.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..contract import ROOT, load, tracks as split_tracks
from ..data.logs import VALIDATION_SHARE, stack_rows
from ..env.geometry import POINT_SCALE, SPEED_SCALE
from ..models.derived import build as build_derived
from ..models.road_model import RoadNet, load_weights
from ..rl.distill import StudentNet
from ..rl.learner import PolicyOnly
from ..runtime import configure

LOOKAHEAD_NAMES = ['5m', '10m', '12.5m', '20m', '30m']
STRAIGHT = 2


def load_frames(path, last_share):
    """Observations, true road points and along-track speeds of the usable rows of one log."""
    data = np.load(path)
    count = len(data['on_road'])
    # progress_scale 100 per lap in the collection config: metres = progress / 100 * lap length.
    metres = data['reward_parts'][:, 0] / 100. * float(data['track_length'])
    speed = np.r_[0., metres[:-1] / 0.1]
    # The speed of a row comes from the step before it, so that step has to be in the same episode and on the road
    # (progress off the road is not paid, so it would read as standing still).
    same_episode = np.r_[False, data['episode'][1:] == data['episode'][:-1]]
    came_on_road = np.r_[False, data['on_road'][:-1]]
    usable = data['on_road'] & same_episode & came_on_road & np.isfinite(data['points']).all((1, 2))
    usable[:int(count * (1 - last_share))] = False
    rows = np.flatnonzero(usable)
    stacks = torch.as_tensor(stack_rows(data['episode'], 4)[rows])
    observations = torch.as_tensor(data['frame'])[stacks].flatten(1, 2)
    return observations, data['points'][rows], speed[rows]


def teacher_q(teacher, points, speed):
    state = np.concatenate([points.reshape(len(points), -1) / POINT_SCALE, speed[:, None] / SPEED_SCALE], axis=1)
    return teacher.q_values(state.astype(np.float32))


def choice_scores(q, actions):
    regret = q.max(1) - q[np.arange(len(q)), actions]
    return {'regret': float(regret.mean()), 'agree': float((actions == q.argmax(1)).mean())}


def read_scores(truth, predicted):
    scores = {}
    for index, name in enumerate(LOOKAHEAD_NAMES):
        true_lateral, predicted_lateral = truth[:, index, 0], predicted[:, index, 0]
        covariance = np.cov(predicted_lateral, true_lateral)[0, 1]
        scores[name] = {
            'r2': float(1 - ((true_lateral - predicted_lateral) ** 2).mean() / true_lateral.var()),
            'slope_prediction_on_truth': float(covariance / true_lateral.var()),
            'slope_truth_on_prediction': float(covariance / predicted_lateral.var()),
            'mae_m': float(np.abs(true_lateral - predicted_lateral).mean()),
        }
    return scores


@torch.inference_mode()
def predict(network, observations, device, student):
    actions, points = [], []
    for start in range(0, len(observations), 512):
        output = network(observations[start:start + 512].to(device))
        if student:
            actions.append(output[0].argmax(1).cpu())
            output = output[1]
        points.append(output.cpu())
    points = torch.cat(points).numpy() * POINT_SCALE
    return (torch.cat(actions).numpy() if student else None), points


def load_model(path, device):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    config = configure(saved['config'], device)
    if 'student' in saved:
        network = StudentNet(config)
        network.load_state_dict(saved['student'])
    else:
        channels = 3 * config['source']['history']
        # A road model that reads a derived channel gets its planes as in the closed loop (RoadPolicy): the frozen
        # model that saw every training track computes them from the frames, and no fold model is loaded.
        derived = build_derived(config['source'].get('derived'), device)
        if derived is not None:
            channels = derived.width(channels)
        network = RoadNet(config, channels)
        load_weights(network, saved['road_model'])
        if derived is not None:
            network = nn.Sequential(derived, network)
    return network.to(device).eval(), 'student' in saved


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--road-models', nargs='*', type=Path, default=[])
    parser.add_argument('--students', nargs='*', type=Path, default=[])
    parser.add_argument('--teacher', type=Path, default=ROOT / 'checkpoints/btr_geometry_teacher_seed831_600k.pt')
    parser.add_argument('--data', type=Path, default=ROOT / load('dataset')['root'] / 'rule',
                        help='A folder of logs of one kind; default: the rule\'s frames of the contract')
    parser.add_argument('--ensemble', action='store_true', help='Also score the mean of the road models\' roads')
    parser.add_argument('--tracks', nargs='+',
                        help='Score every frame of these tracks as one group instead of the three groups: a quick check')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    saved_teacher = torch.load(args.teacher, map_location='cpu', weights_only=True)
    teacher = PolicyOnly(configure(saved_teacher['config'], device), saved_teacher['online'])
    models = {path: load_model(path, device) for path in args.road_models + args.students}
    # A model is reported under its file name, or its folder and file name when two models share a file name.
    file_names = [path.name for path in models]
    label = {path: path.name if file_names.count(path.name) == 1 else f'{path.parent.name}/{path.name}'
             for path in models}
    names = list(label.values())
    if args.ensemble:
        names.append(f'mean of {len(args.road_models)} road models')

    sampled = sorted(np.random.default_rng(0).choice(split_tracks('train'), 60, replace=False))
    groups = {'builtin_heldout': (split_tracks('unseen_builtin'), 1.0),
              'heldout_addons': (split_tracks('unseen_addon'), VALIDATION_SHARE),
              'student_train_tracks': (sampled, VALIDATION_SHARE)}
    if args.tracks:
        groups = {'tracks': (args.tracks, 1.0)}

    report = {'teacher': str(args.teacher), 'groups': {}, 'tracks': {}}
    for group, (tracks, last_share) in groups.items():
        collected = {'truth': [], 'q': [], 'q_at_14': [],
                     **{name: {'actions': [], 'points': [], 'teacher_on_points': []} for name in names}}
        for track in tracks:
            observations, truth, speed = load_frames(args.data / f'{track}.npz', last_share)
            q = teacher_q(teacher, truth, speed)
            q_at_14 = teacher_q(teacher, truth, np.full(len(speed), 14.))
            per_track = {'frames': len(truth), 'straight': choice_scores(q, np.full(len(q), STRAIGHT))}
            road_model_points = []
            collected['truth'].append(truth)
            collected['q'].append(q)
            collected['q_at_14'].append(q_at_14)
            readings = {}
            for path, (network, is_student) in models.items():
                actions, points = predict(network, observations, device, is_student)
                readings[label[path]] = (actions, points)
                if not is_student:
                    road_model_points.append(points)
            if args.ensemble:
                readings[names[-1]] = (None, np.mean(road_model_points, axis=0))
            for name, (actions, points) in readings.items():
                # The modular pipeline: the teacher steers on the road the model reads.
                teacher_on_points = teacher_q(teacher, points, speed).argmax(1)
                if actions is None:
                    actions = teacher_on_points
                collected[name]['actions'].append(actions)
                collected[name]['points'].append(points)
                collected[name]['teacher_on_points'].append(teacher_on_points)
                per_track[name] = choice_scores(q, actions)
            report['tracks'][track] = {'group': group, **per_track}
        truth, q = np.concatenate(collected['truth']), np.concatenate(collected['q'])
        summary = {'tracks': len(tracks), 'frames': len(truth),
                   'straight': choice_scores(q, np.full(len(q), STRAIGHT)),
                   'teacher_at_14_m_per_s': choice_scores(q, np.concatenate(collected['q_at_14']).argmax(1))}
        for name in names:
            summary[name] = {**choice_scores(q, np.concatenate(collected[name]['actions'])),
                             'teacher_on_its_road': choice_scores(q, np.concatenate(collected[name]['teacher_on_points'])),
                             'read': read_scores(truth, np.concatenate(collected[name]['points']))}
        report['groups'][group] = summary

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for group, summary in report['groups'].items():
        print(f"{group}: {summary['tracks']} tracks, {summary['frames']} frames; regret of driving straight "
              f"{summary['straight']['regret']:.3f}, of the teacher at 14 m/s {summary['teacher_at_14_m_per_s']['regret']:.3f}")
        for name in names:
            scores = summary[name]
            read = '  '.join(f"{distance} R2 {scores['read'][distance]['r2']:.2f} slopes "
                             f"{scores['read'][distance]['slope_prediction_on_truth']:.2f}/"
                             f"{scores['read'][distance]['slope_truth_on_prediction']:.2f}"
                             for distance in ('5m', '12.5m', '30m'))
            print(f"  {name:24s} regret {scores['regret']:.3f} agree {scores['agree']:.2f} "
                  f"(teacher on its road {scores['teacher_on_its_road']['regret']:.3f}) | {read}")


if __name__ == '__main__':
    main()
