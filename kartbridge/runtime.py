"""Portable configuration and policy checkpoint IO."""
import json
from copy import deepcopy

import torch
import yaml

from .contract import ROOT, resolve


def configure(config, device=None):
    config = deepcopy(config)
    config['source']['asset_root'] = str(ROOT / config['source']['asset_root'])
    device = device or config['network']['device']
    config['network']['device'] = ('cuda:0' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    return config


def load_config(path=ROOT / 'configs/btr_rgb.yaml', device=None):
    """A method config with its contract references resolved (contract.resolve) and its paths made absolute."""
    return configure(resolve(yaml.safe_load(path.read_text())), device)


def save_policy(path, config, learner, steps, valid_steps, track_steps):
    portable = deepcopy(config)
    portable['source']['asset_root'] = 'assets/stk-1.5'
    # The device the run trained on may not exist where the policy is read; "auto" picks one there.
    portable['network']['device'] = 'auto'
    temporary = path.with_suffix('.tmp')
    saved = {'config': portable, 'online': learner.online.state_dict(),
             'env_steps': steps, 'valid_steps': valid_steps, 'grad_steps': learner.grad_steps,
             'track_steps': track_steps}
    if learner.road_head is not None:
        saved['road_head'] = learner.road_head.state_dict()
    torch.save(saved, temporary)
    temporary.replace(path)


def trim_episode_log(path, steps):
    """Keep the episodes a resumed run has already counted, and return how many there are.

    A run resumes from its last checkpoint and drives the decisions after it again, so the episodes that ended after
    the checkpoint are dropped. A machine that goes down while a line is written leaves that line unfinished, and
    on WSL padded with zero bytes; such a line does not parse and is dropped as well.
    """
    kept = []
    for line in path.read_bytes().split(b'\n'):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row['env_steps'] <= steps:
            kept.append(line + b'\n')
    path.write_bytes(b''.join(kept))
    return len(kept)
