"""Train the BTR learner on the transitions of the contract's logs instead of on its own driving: the offline testbed.

A change to the Q-function or the learner gets a reading here in about 15 minutes before an online run is asked for.
The config's offline section names the kind of frames and the split; read the policies with kartbridge.eval.q_probe.

uv run python -m kartbridge.rl.offline --config configs/offline_local.yaml --output runs/offline/local_seed831
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..contract import log_path, tracks
from ..data.logs import COMPLETED, FAILED, REWARD_PARTS, load_logs
from ..runtime import load_config, save_policy
from .learner import Learner


def rewards(reward_parts, track_length, reward_config, progress_per_metre):
    """The reward of each logged transition; progress is paid per lap fraction, or per metre when a rate is given."""
    parts = dict(zip(REWARD_PARTS, reward_parts.T))
    if progress_per_metre is not None:
        metres = parts['progress'] / reward_config['progress_scale'] * track_length
        parts['progress'] = metres * progress_per_metre
    return sum(parts.values())


def n_step(reward, ended, valid, n, gamma, completion_is_terminal):
    """Turn the logged rows of one track into the n-step transitions that training would have stored.

    A return runs for up to n rows and stops early at the end of an episode or before an invalid row, as
    replay.NStep does. Per row: the discounted reward sum, the discount on the bootstrap value, the row
    whose frame is bootstrapped from, and whether the row can be sampled. A row cannot be sampled when its
    own transition is invalid, or when its return needs a frame that was never logged: the one after a
    time limit, after the last row, or after a completed lap that is not treated as the end of the value.
    """
    rows = len(reward)
    returns = np.zeros(rows, dtype=np.float32)
    discounts = np.zeros(rows, dtype=np.float32)
    bootstrap_rows = np.zeros(rows, dtype=np.int64)
    usable = np.zeros(rows, dtype=bool)
    terminal = {FAILED, COMPLETED} if completion_is_terminal else {FAILED}
    for row in range(rows):
        if not valid[row]:
            continue
        last = row
        for step in range(n):
            last = row + step
            returns[row] += gamma ** step * reward[last]
            if ended[last] or last + 1 == rows or not valid[last + 1]:
                break
        if ended[last] in terminal:
            usable[row] = True
        elif not ended[last] and last + 1 < rows:
            usable[row] = True
            discounts[row] = gamma ** (last - row + 1)
            bootstrap_rows[row] = last + 1
    return returns, discounts, bootstrap_rows, usable


class Logged:
    """The logged transitions of several tracks, sampled uniformly. Stands in for Replay in Learner.update.

    The frames are held once each and read as stacks when a batch is sampled, as the replay does."""

    def __init__(self, config, only=None):
        cfg, offline, source = config['training'], config['offline'], config['source']
        names = only or tracks(offline['split'])
        paths = {track: log_path(offline['kind'], track, offline.get('root')) for track in names}
        self.frames, points, _, rows = load_logs(paths, source['history'], offline.get('frames_on_disk', False))
        returns, discounts, bootstrap_rows, usable, actions, track_index = [], [], [], [], [], []
        for index, (track, path) in enumerate(paths.items()):
            data = np.load(path)
            start = rows[track].start
            reward = rewards(data['reward_parts'], float(data['track_length']), source['reward'],
                             offline['progress_per_metre'])
            track_rows = n_step(reward, data['ended'], data['valid'], cfg['n_step'], cfg['gamma'],
                                offline['completion_is_terminal'])
            returns.append(track_rows[0])
            discounts.append(track_rows[1])
            bootstrap_rows.append(track_rows[2] + start)
            usable.append(np.flatnonzero(track_rows[3]) + start)
            actions.append(data['action'])
            track_index.append(np.full(len(data['action']), index, dtype=np.int64))
        self.returns, self.discounts = np.concatenate(returns), np.concatenate(discounts)
        self.bootstrap_rows, self.usable = np.concatenate(bootstrap_rows), np.concatenate(usable)
        self.actions = np.concatenate(actions)
        # The track of each row, as its index among the tracks trained on: the label of a track adversary.
        self.tracks = np.concatenate(track_index)
        # The road ahead at each row, the label of the learner's road head when it has one.
        self.points = points.numpy().astype(np.float32) if cfg.get('road_head') else None

    def sample(self, batch_size, beta, rng):
        rows = rng.choice(self.usable, batch_size)
        batch = {'obs': self.frames[rows], 'next_obs': self.frames[self.bootstrap_rows[rows]],
                 'action': self.actions[rows], 'reward': self.returns[rows], 'discount': self.discounts[rows],
                 'weight': np.ones(batch_size, dtype=np.float32)}
        if self.points is not None:
            batch['points'] = self.points[rows]
        batch['track'] = self.tracks[rows]
        return rows, batch

    def update_priorities(self, rows, errors):
        """Sampling is uniform, so there is nothing to update."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--updates', type=int, help='Gradient steps; default: offline.updates')
    parser.add_argument('--device', help='auto, cpu or cuda:0')
    parser.add_argument('--root', type=Path, help="The folder of the contract's logs; default: the dataset's root")
    parser.add_argument('--tracks', nargs='+', help="These tracks instead of the config's split: a quick check")
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = load_config(args.config, args.device)
    if args.seed is not None:
        config['seed'] = args.seed
    if args.updates is not None:
        config['offline']['updates'] = args.updates
    adversary = config['training'].get('track_adversary')
    if adversary:
        # The adversary's weight ramps up over the whole run unless the config says otherwise.
        adversary.setdefault('ramp_updates', config['offline']['updates'])
    output = args.output or Path(f'runs/offline/{args.config.stem}_seed{config["seed"]}')
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    if args.root is not None:
        # A string: the config is saved in the checkpoint, which loads only plain types.
        config['offline']['root'] = str(args.root)
    logged = Logged(config, args.tracks)
    learner = Learner(config)
    print(f'{len(logged.usable)} of {len(logged.actions)} logged transitions can be sampled', flush=True)
    for update in range(1, config['offline']['updates'] + 1):
        metrics = learner.update(logged, rng)
        if update % 2000 == 0:
            print(f'update {update}: loss {metrics["loss"]:.3f}, mean Q {metrics["mean_q"]:.2f}', flush=True)
        if update % config['offline']['checkpoint_every'] == 0:
            save_policy(output / f'policy_{update}.pt', config, learner, len(logged.actions), len(logged.usable), {})
    save_policy(output / 'policy.pt', config, learner, len(logged.actions), len(logged.usable), {})
    print(f'Checkpoint: {output / "policy.pt"}', flush=True)


if __name__ == '__main__':
    main()
