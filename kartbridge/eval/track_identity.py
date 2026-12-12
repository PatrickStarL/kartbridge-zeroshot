#!/usr/bin/env python3
"""How well a BTR policy's encoder names the training track, and the erasers and the mask of the track-erasure arms.

Three commands, all on the contract's frames of the training split (the rule's kind by default), never on unseen tracks:

- measure: a fresh linear probe names the track from the policy's features (with the policy's own mask and eraser),
  fitted on even episodes and scored on odd ones. 0 is chance and 1 is perfect (balanced accuracy, rescaled).
- fit: LEACE (kartbridge/rl/track_eraser.py) on a trained policy's features, and the control that erases as many random
  whitened directions, with two seeds; saved next to the checkpoint as eraser_leace.pt, eraser_random0.pt and
  eraser_random1.pt, which the configs' network.feature_eraser names.
- mask: a mask file for network.input_mask (kartbridge/rl/input_mask.py): the keep pattern of an earlier mask, and as
  its fill the mean frame stack of the training split.

uv run python -m kartbridge.eval.track_identity measure --checkpoint runs/offline/contract_detach_seed831/policy.pt \
    --output runs/studies/track_identity/contract_detach_seed831.json
uv run python -m kartbridge.eval.track_identity fit --checkpoint runs/offline/contract_detach_seed831/policy.pt
uv run python -m kartbridge.eval.track_identity mask --keep-from runs/masks/background_mask.pt \
    --output runs/masks/background_contract.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..contract import log_path, tracks
from ..data.logs import stacked_observations
from ..rl.learner import PolicyOnly
from ..rl.track_eraser import fit_eraser
from ..runtime import configure


def frames(kind, track, root, history, every):
    """Every `every`-th stack of one track's log and the episode of each."""
    data = np.load(log_path(kind, track, root))
    return stacked_observations(data, history)[::every], data['episode'][::every]


@torch.inference_mode()
def encode(network, observations):
    out = []
    for start in range(0, len(observations), 256):
        out.append(network.encode(torch.as_tensor(observations[start:start + 256], device=network.device)).float().cpu())
    return torch.cat(out)


def features_of(checkpoint, args):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = configure(state['config'])
    network = PolicyOnly(config, state['online']).network
    names = args.tracks or tracks(args.split)
    x, y, episodes = [], [], []
    for index, track in enumerate(names):
        observations, episode = frames(args.kind, track, args.root, config['source']['history'], args.every)
        x.append(encode(network, observations))
        y.append(torch.full((len(observations),), index))
        episodes.append(episode)
    return network, names, torch.cat(x), torch.cat(y), np.concatenate(episodes)


def standardize(fit, *others):
    mean, std = fit.mean(0), fit.std(0) + 1e-6
    return [(x - mean) / std for x in (fit, *others)]


def linear_identity(x, y, episodes, classes, device, epochs=200, seed=0):
    """A linear probe fitted on even episodes, its balanced accuracy on odd ones, rescaled so that chance is 0."""
    even = torch.as_tensor(episodes % 2 == 0)
    x_fit, x_test = standardize(x[even], x[~even])
    y_fit, y_test = y[even], y[~even]
    torch.manual_seed(seed)
    model = torch.nn.Linear(x.shape[1], classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    x_fit, y_fit = x_fit.to(device), y_fit.to(device)
    for _ in range(epochs):
        for index in torch.randperm(len(x_fit), device=device).split(512):
            loss = torch.nn.functional.cross_entropy(model(x_fit[index]), y_fit[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        predicted = model(x_test.to(device)).argmax(1).cpu()
    recalls = [float((predicted[y_test == c] == c).float().mean()) for c in range(classes) if (y_test == c).any()]
    accuracy = float(np.mean(recalls))
    return (accuracy - 1 / classes) / (1 - 1 / classes)


def measure(args):
    network, names, x, y, episodes = features_of(args.checkpoint, args)
    score = linear_identity(x, y, episodes, len(names), network.device)
    report = {'checkpoint': str(args.checkpoint), 'kind': args.kind, 'tracks': len(names), 'frames': len(x),
              'every': args.every, 'linear_identity': score}
    print(f'{args.checkpoint}: linear identity {score:.2f} over {len(names)} tracks, {len(x)} frames', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


def fit(args):
    network, names, x, y, _ = features_of(args.checkpoint, args)
    if getattr(network, 'eraser', None) is not None:
        raise SystemExit('the checkpoint already erases its features; fit on the policy it was trained from')
    erasers = {'leace': fit_eraser(x, y, len(names))}
    for seed in (0, 1):
        erasers[f'random{seed}'] = fit_eraser(x, y, len(names), seed=seed)
    for name, (mean, matrix, directions) in erasers.items():
        path = args.checkpoint.parent / f'eraser_{name}.pt'
        torch.save({'mean': mean, 'matrix': matrix, 'directions': directions, 'checkpoint': str(args.checkpoint),
                    'kind': args.kind, 'tracks': len(names), 'every': args.every}, path)
        print(f'{path}: {directions} directions, fitted on {len(x)} frames of {len(names)} tracks', flush=True)


def mask(args):
    keep = torch.load(args.keep_from, map_location='cpu', weights_only=True)['keep']
    total, count, history = None, 0, args.history
    for track in args.tracks or tracks(args.split):
        observations, _ = frames(args.kind, track, args.root, history, args.every)
        part = torch.as_tensor(observations, dtype=torch.float64).sum(0)
        total = part if total is None else total + part
        count += len(observations)
    fill = (total / count).float()[None]
    if fill.shape[-2:] != keep.shape[-2:]:
        raise SystemExit(f'the keep pattern is {tuple(keep.shape[-2:])}, the frames {tuple(fill.shape[-2:])}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'keep': keep, 'fill': fill, 'keep_from': str(args.keep_from), 'kind': args.kind, 'frames': count},
               args.output)
    print(f'{args.output}: {float(1 - keep.mean()):.0%} of the frame masked, fill from {count} stacks', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('measure', 'fit', 'mask'):
        command = commands.add_parser(name)
        command.add_argument('--kind', default='rule')
        command.add_argument('--split', default='train')
        command.add_argument('--tracks', nargs='+', help="These tracks instead of the split's: a quick check")
        command.add_argument('--root', help="The folder of the contract's logs; default: the dataset's root")
        command.add_argument('--every', type=int, default=4, help='Use every n-th stack of each log')
        if name in ('measure', 'fit'):
            command.add_argument('--checkpoint', required=True, type=Path)
        if name == 'measure':
            command.add_argument('--output', required=True, type=Path)
        if name == 'mask':
            command.add_argument('--keep-from', required=True, type=Path)
            command.add_argument('--history', type=int, default=4)
            command.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    {'measure': measure, 'fit': fit, 'mask': mask}[args.command](args)


if __name__ == '__main__':
    main()
