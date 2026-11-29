"""Which add-on tracks are downloaded, how they are checked, and which archives are refused, without the network."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('fetch_addons', Path(__file__).parent.parent / 'tools/setup/fetch_addons.py')
fetch_addons = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_addons)


def test_by_default_only_add_on_tracks_of_the_training_and_unseen_splits_are_fetched():
    splits = {'splits': {'train': ['addon_a', 'builtin_b'], 'unseen_addon': ['addon_c'], 'test': ['builtin_d'],
                         'extra_reference_only': ['addon_e'], 'protected_versions': ['addon_f']},
              'tracks': {name: {'source': name.split('_')[0]} for name in
                         ('addon_a', 'builtin_b', 'addon_c', 'builtin_d', 'addon_e', 'addon_f')}}
    assert list(fetch_addons.wanted_tracks(splits, None, False)) == ['addon_a', 'addon_c']
    assert list(fetch_addons.wanted_tracks(splits, None, True)) == ['addon_a', 'addon_c', 'addon_e']
    assert list(fetch_addons.wanted_tracks(splits, ['builtin_b', 'addon_f'], False)) == ['addon_f']


def test_a_track_folder_hash_changes_with_any_file_and_with_a_file_name(tmp_path):
    folder = tmp_path / 'track'
    (folder / 'textures').mkdir(parents=True)
    (folder / 'track.xml').write_text('<track/>')
    (folder / 'textures' / 'road.png').write_bytes(b'road')
    first = fetch_addons.folder_hash(folder)
    (folder / 'textures' / 'road.png').write_bytes(b'Road')
    second = fetch_addons.folder_hash(folder)
    (folder / 'textures' / 'road.png').rename(folder / 'textures' / 'grass.png')
    assert len({first, second, fetch_addons.folder_hash(folder)}) == 3


def test_archive_members_that_leave_their_folder_are_reported():
    names = ['track.xml', 'textures/road.png', '../outside.txt', '/etc/passwd', 'a/../../b']
    assert fetch_addons.unsafe_members(names) == ['../outside.txt', '/etc/passwd', 'a/../../b']
