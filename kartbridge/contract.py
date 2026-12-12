"""The contract's three files in configs/contract/: the track splits, the dataset and the evaluation.

Every track list, every kind of labelled frames and every scoring rule is read from there, so that two methods
trained and scored through this package used the same tracks, data and rules (docs/benchmark.md).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / 'configs' / 'contract'


def load(name):
    """One of the contract's files: 'splits', 'dataset' or 'evaluation'."""
    return json.loads((CONTRACT / f'{name}.json').read_text())


def tracks(name):
    """The tracks of a split (e.g. 'train', 'test') or of a group of splits ('unseen'), in their listed order."""
    splits = load('splits')
    if name in splits['groups']:
        return [track for part in splits['groups'][name] for track in splits['splits'][part]]
    return list(splits['splits'][name])


def karts(name):
    """A named list of karts of the dataset ('training'); None stays None, the config's own kart."""
    return None if name is None else list(load('dataset')['karts'][name])


def online_conditions():
    """The per-episode conditions of an online method, as SourceEnv's `conditions` take them."""
    conditions = []
    for condition in load('dataset')['online_conditions']['conditions']:
        conditions.append({'weight': condition['weight'], 'karts': karts(condition['karts']),
                           'action_delay': condition['action_delay'], 'opponents': condition['opponents']})
    return conditions


def log_path(kind, track, root=None):
    """Where the log of one kind of frames of one track lies."""
    return Path(root or ROOT / load('dataset')['root']) / kind / f'{track}.npz'


def resolve(config):
    """A method config with its contract references filled in: `train_split` becomes `train_tracks`, and
    `conditions: contract` becomes the dataset's online conditions."""
    source = config['source']
    if 'train_split' in source:
        source['train_tracks'] = tracks(source['train_split'])
    if source.get('conditions') == 'contract':
        source['conditions'] = online_conditions()
    return config
