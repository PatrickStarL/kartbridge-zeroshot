"""Mario Kart Wii's scores: the summary counts the 32 tracks and their groups, refuses a half run, and the oracle's
road ahead is read in the kart's frame (tools/mkw/report.py, tools/mkw/route.py)."""
import argparse
import json

import numpy as np
import pytest

from kartbridge.contract import load
from tools.mkw.report import summary
from tools.mkw.route import road_points

GROUPS = load('evaluation')['mkw']['groups']


def write(path, tracks, finished, controller='pipeline'):
    """A drive.py report: 5 starts on each track, the first `finished(track)` of them finish the lap."""
    episodes = [{'savestate': f'{track}.sav', 'perturb_action': start, 'completed': start < finished(track),
                 'highest_progress': 1. if start < finished(track) else 0.4}
                for track in tracks for start in range(5)]
    path.write_text(json.dumps({'controller': controller, 'episodes': episodes}))


def score(folder, runs, base=None, allow_partial=False):
    out = folder / 'summary.json'
    summary(argparse.Namespace(runs=runs, base=base, reports=folder, races=None, vs=[], allow_partial=allow_partial, output=out))
    return json.loads(out.read_text())


def test_the_summary_counts_both_halves_of_the_32_tracks_and_each_group(tmp_path):
    easier = set(GROUPS['easier'])
    write(tmp_path / 'tracks_ours.json', GROUPS['easier'], lambda track: 5)
    write(tmp_path / 'tracks_more_ours.json', GROUPS['harder'], lambda track: 1)
    write(tmp_path / 'tracks_other.json', GROUPS['easier'] + GROUPS['harder'],
          lambda track: 1 if track in easier else 0)
    report = score(tmp_path, ['ours', 'other'], base='ours')
    ours = report['methods']['ours']
    assert ours['all']['starts'] == 160 and ours['all']['completed'] == 80 + 16
    assert ours['easier']['completed'] == 80 and ours['harder']['completed'] == 16
    gap = report['differences']['other']
    assert gap['tracks'] == 32 and gap['completed'] == 16 - 96
    assert gap['completed_multiple_of_base'] == pytest.approx(96 / 16)


def test_a_method_that_lacks_tracks_is_refused_unless_asked(tmp_path):
    write(tmp_path / 'tracks_half.json', GROUPS['easier'], lambda track: 2)
    with pytest.raises(SystemExit):
        score(tmp_path, ['half'])
    assert score(tmp_path, ['half'], allow_partial=True)['methods']['half']['all']['starts'] == 80


def test_the_oracle_is_reported_as_a_diagnostic(tmp_path):
    tracks = GROUPS['easier'] + GROUPS['harder']
    write(tmp_path / 'oracle.json', tracks, lambda track: 4, controller='oracle')
    assert score(tmp_path, ['oracle'])['methods']['oracle']['kind_of_result'] == 'diagnostic'


def test_the_route_ahead_is_read_in_the_karts_frame():
    # A straight route along +z, 100,000 units long; the kart at its start, facing +z (no rotation).
    grid = (np.arange(2000) + 0.5) / 2000
    route = {'grid': grid, 'route': np.stack([np.zeros(2000), np.zeros(2000), grid * 1e5], axis=1),
             'arc': grid * 1e5 - grid[0] * 1e5, 'length': 1e5}
    state = {'race_completion': 1. + grid[0], 'position': [0., 0., grid[0] * 1e5], 'rotation': [0., 0., 0., 1.]}
    points = road_points(route, state, scale=0.0025, sign=1.)
    np.testing.assert_allclose(points[:, 0], 0., atol=1e-3)
    np.testing.assert_allclose(points[:, 1], [5., 10., 12.5, 20., 30.], rtol=1e-3)
    # The kart a little to the left of the route: the route lies to its right, on the side sign names.
    state['position'] = [-400., 0., grid[0] * 1e5]
    assert (road_points(route, state, scale=0.0025, sign=1.)[:, 0] * road_points(route, state, scale=0.0025, sign=-1.)[:, 0] < 0).all()
