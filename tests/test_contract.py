"""The contract's files agree with each other and with every config that trains on them (docs/benchmark.md)."""
from pathlib import Path

import yaml

from kartbridge.contract import load, online_conditions, tracks
from kartbridge.data.augment import AUGMENTATIONS

ROOT = Path(__file__).resolve().parent.parent
SPLITS = load('splits')
DATASET = load('dataset')


def test_no_other_split_holds_an_unseen_or_test_track_or_a_version_of_one():
    # btr_original is left out: the original BTR baseline trained on three tracks that are unseen for every other model.
    protected = set(tracks('unseen') + tracks('test') + tracks('protected_versions'))
    for split in ('train', 'extra_reference_only'):
        assert not set(tracks(split)) & protected, split


def test_the_splits_have_the_sizes_the_documents_name():
    sizes = {split: len(names) for split, names in SPLITS['splits'].items()}
    assert sizes == {'train': 253, 'unseen_builtin': 6, 'unseen_addon': 24, 'test': 2, 'btr_original': 3,
                     'protected_versions': 15, 'extra_reference_only': 113}
    assert len(set(tracks('train'))) == 253


def test_every_add_on_track_is_pinned_to_an_archive_and_a_hash():
    for split in ('train', 'unseen_addon', 'extra_reference_only'):
        for name in tracks(split):
            pin = SPLITS['tracks'][name]
            if pin['source'] == 'addon':
                assert pin['file'].startswith('https://') and len(pin['sha256']) == 64 and pin['revision'] >= 1, name


def test_every_method_config_names_a_split_and_copies_no_track_list():
    for path in sorted((ROOT / 'configs').glob('*.yaml')):
        config = yaml.safe_load(path.read_text())
        if 'source' not in config:
            continue
        assert 'train_tracks' not in config['source'], path.name
        assert config['source']['train_split'] in SPLITS['splits'], path.name
        offline = config.get('offline')
        if offline:
            assert offline['kind'] in DATASET['kinds'] and offline['split'] in SPLITS['splits'], path.name


def test_every_road_recipe_uses_kinds_splits_and_augmentations_of_the_contract():
    for path in sorted((ROOT / 'configs').glob('road_*.yaml')):
        recipe = yaml.safe_load(path.read_text())['road_model']
        assert set(recipe['augment']) <= set(AUGMENTATIONS), path.name
        for entry in recipe['data']:
            kind = DATASET['kinds'][entry['kind']]
            assert entry['split'] in kind['splits'], path.name
            # Only a recipe marked as a reference outside the contract may train on reference-only frames.
            assert not kind.get('reference_only') or recipe.get('reference_only'), path.name


def test_the_contract_lists_the_augmentations_in_the_order_the_code_applies_them():
    assert tuple(DATASET['augment']['order']) == AUGMENTATIONS


def test_each_online_condition_weighs_as_many_frames_as_its_kinds_have_and_drives_as_they_do():
    training_kinds = {name: kind for name, kind in DATASET['kinds'].items()
                      if not kind.get('reference_only') and 'train' in kind['splits']}
    listed = [name for condition in DATASET['online_conditions']['conditions'] for name in condition['kinds']]
    assert sorted(listed) == sorted(training_kinds)
    for condition, resolved in zip(DATASET['online_conditions']['conditions'], online_conditions()):
        assert condition['weight'] == sum(training_kinds[name]['frames'] for name in condition['kinds'])
        for name in condition['kinds']:
            kind = training_kinds[name]
            assert (kind['karts'], kind['action_delays'], kind['opponents']) == (
                condition['karts'], condition['action_delay'], condition['opponents'])
        assert resolved['karts'] == (None if condition['karts'] is None else DATASET['karts'][condition['karts']])


def test_every_kind_of_the_contract_collects_the_masks_a_reader_may_take():
    # The labels of kartbridge.env.seg_labels, one plane per class: the contract asks for them in every kind, and the
    # derived channel a reader takes has as many planes as there are classes.
    from kartbridge.env.seg_labels import CLASSES
    from kartbridge.models.derived import CHANNELS
    assert CLASSES == ('track', 'self', 'other', 'sky')
    assert CHANNELS['masks'] == len(CLASSES)
    for name, kind in DATASET['kinds'].items():
        if kind.get('reference_only'):
            continue
        assert kind.get('seg') is True, name


def test_every_checkpoint_a_collector_drives_with_is_tracked():
    for collector in DATASET['collectors'].values():
        for path in collector['road_models'] + [collector['teacher']] + [collector.get('odometry', collector['teacher'])]:
            assert (ROOT / path).is_file(), path


def test_every_kind_of_the_contract_is_released_as_one_pinned_archive():
    kinds = [kind for kind, spec in DATASET['kinds'].items() if not spec.get('reference_only')]
    for key, version in (('release', 'v1'), ('release_v2', 'v2')):
        release = DATASET[key]
        assert release['version'] == version
        assert sorted(release['archives']) == sorted(kinds)
        for kind, pin in release['archives'].items():
            assert pin['file'] == f'contract_{version}_{kind}.tar.zst'
            assert pin['bytes'] > 0 and len(pin['sha256']) == 64 and int(pin['sha256'], 16) >= 0, kind
