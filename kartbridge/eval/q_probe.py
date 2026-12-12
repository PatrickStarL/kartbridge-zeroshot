"""Read a BTR policy's Q-values on labelled frames: what the value follows, and how well it ranks the actions.

Per track, on on-road frames: the value along the lap, how much of its variance the lap position explains,
the spread between the five actions, and how often the greedy action agrees with the steering rule on the
true road. The frames come from pure pursuit with random bursts (the contract's kind rule), not from the policy's
own driving. Read the offline testbed's policies with it on unseen tracks, not by driving them.

uv run python -m kartbridge.eval.q_probe --checkpoint runs/offline/local_seed831/policy.pt \
    --tracks lighthouse hacienda zengarden snowtuxpeak scotland abyss --output runs/studies/q_probe/local.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..contract import ROOT, load
from ..data.logs import stacked_observations
from ..env.geometry import AIM_INDEX, steering_action
from ..rl.learner import PolicyOnly
from ..runtime import configure

LAP_BINS = 20


def explained_by_groups(values, groups):
    """Share of the variance of `values` that the group means account for."""
    means = np.zeros(groups.max() + 1)
    for group in np.unique(groups):
        means[group] = values[groups == group].mean()
    return float(1 - np.var(values - means[groups]) / np.var(values))


def probe(policy, steering, history, data):
    keep = data['on_road']
    observations = stacked_observations(data, history)[keep]
    points, lap_fraction = data['points'][keep], data['lap_fraction'][keep]
    q = np.concatenate([policy.q_values(observations[start:start + 256])
                        for start in range(0, len(observations), 256)])
    value = q.max(1)
    ranked = np.sort(q, axis=1)
    greedy = q.argmax(1)
    rule = np.array([steering_action(aim, steering) for aim in points[:, AIM_INDEX]])
    straight = steering.index(0.)
    lap_bin = np.minimum((lap_fraction * LAP_BINS).astype(int), LAP_BINS - 1)
    return {
        'frames': int(keep.sum()),
        'value_mean': float(value.mean()),
        'value_std': float(value.std()),
        'value_by_lap_bin': [float(value[lap_bin == index].mean()) if (lap_bin == index).any() else None
                             for index in range(LAP_BINS)],
        'value_variance_explained_by_lap_position': explained_by_groups(value, lap_bin),
        'best_minus_worst_action': float((ranked[:, -1] - ranked[:, 0]).mean()),
        'best_minus_second_action': float((ranked[:, -1] - ranked[:, -2]).mean()),
        'greedy_action_counts': np.bincount(greedy, minlength=len(steering)).tolist(),
        'rule_action_counts': np.bincount(rule, minlength=len(steering)).tolist(),
        'greedy_same_as_rule': float((greedy == rule).mean()),
        'greedy_within_one_level_of_rule': float((np.abs(greedy - rule) <= 1).mean()),
        # Always steering straight, for scale: the rule is within one level of straight on most frames.
        'straight_same_as_rule': float((rule == straight).mean()),
        'straight_within_one_level_of_rule': float((np.abs(rule - straight) <= 1).mean()),
    }, value


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--data', type=Path, default=ROOT / load('dataset')['root'] / 'rule',
                        help="A folder of logs; default: the rule's frames of the contract")
    parser.add_argument('--tracks', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = configure(state['config'])
    policy = PolicyOnly(config, state['online'])
    steering = config['source']['steering']
    train_tracks = config['source']['train_tracks']

    report = {'checkpoint': args.checkpoint.name, 'train_tracks': train_tracks, 'lap_bins': LAP_BINS, 'tracks': {}}
    values = {}
    for track in args.tracks:
        report['tracks'][track], values[track] = probe(policy, steering, config['source']['history'],
                                                       np.load(args.data / f'{track}.npz'))
        row = report['tracks'][track]
        print(f'{track}: value {row["value_mean"]:.2f} +- {row["value_std"]:.2f}, '
              f'lap position explains {row["value_variance_explained_by_lap_position"]:.0%}, '
              f'best - worst action {row["best_minus_worst_action"]:.3f}, '
              f'greedy within one level of the rule {row["greedy_within_one_level_of_rule"]:.0%} '
              f'(always straight: {row["straight_within_one_level_of_rule"]:.0%})', flush=True)

    # Across the training tracks: how much of the value is "which track am I on".
    probed = [track for track in args.tracks if track in train_tracks]
    report['value_variance_explained_by_track_identity'] = None
    # Needs two training tracks or more; on unseen tracks only, there is nothing to tell apart.
    if len(probed) > 1:
        pooled = np.concatenate([values[track] for track in probed])
        identity = np.concatenate([np.full(len(values[track]), index) for index, track in enumerate(probed)])
        report['value_variance_explained_by_track_identity'] = explained_by_groups(pooled, identity)
        print(f'track identity explains {report["value_variance_explained_by_track_identity"]:.0%} '
              f'of the value variance over {probed}', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
