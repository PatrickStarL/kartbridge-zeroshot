"""The check of a collection against the dataset contract (kartbridge.data.check), and the camera the mask labels
need, without the simulator."""
from types import SimpleNamespace

import numpy as np
import pytest

from kartbridge.contract import load
from kartbridge.data.check import check_log
from kartbridge.data.collect import new_log
from kartbridge.env.source import SourceEnv

DATASET = load('dataset')
FRAME = DATASET['frame']


class Log(dict):
    """Stands in for a loaded .npz: its arrays, and their names as `files`."""

    @property
    def files(self):
        return list(self)


def log_of(kind, **changes):
    source = {'width': FRAME['width'], 'height': FRAME['height'], 'seg': True}
    log = Log(new_log(kind['frames'], source), refused_starts=0, track_length=1000.)
    log['kart'][:] = 'tux' if kind['karts'] is None else DATASET['karts'][kind['karts']][0]
    log['opponents'][:] = kind['opponents']
    log['attachment'][:] = 'NOTHING'
    log.update(changes)
    return log


def test_a_log_collected_as_its_kind_says_passes():
    for name in ('rule', 'traffic'):
        kind = DATASET['kinds'][name]
        broken, coverage = check_log(log_of(kind), kind, FRAME)
        assert broken == [] and coverage['frames'] == kind['frames']


def test_a_log_with_other_frames_karts_or_opponents_breaks_the_rules():
    kind = DATASET['kinds']['rule']
    short = log_of(kind)
    short = Log({key: value[:-1] if isinstance(value, np.ndarray) else value for key, value in short.items()})
    other_kart = log_of(kind)
    other_kart['kart'][3] = 'gnu'
    traffic = log_of(kind)
    traffic['opponents'][:] = 4
    for log in (short, other_kart, traffic):
        broken, _ = check_log(log, kind, FRAME)
        assert len(broken) == 1, broken


def test_mask_labels_refuse_a_game_that_exposes_no_camera():
    # The official pystk2 0.7.4 leaves players[i].camera empty; masks from a made-up projection would be wrong labels.
    game = SimpleNamespace(race=SimpleNamespace(render_data=[SimpleNamespace(depth=np.ones((2, 2)))]),
                           world=SimpleNamespace(players=[SimpleNamespace(camera=None)]))
    with pytest.raises(RuntimeError, match='build_pystk2_camera'):
        SourceEnv.camera_frame(game)
    camera = SimpleNamespace(view=np.eye(4), projection=np.eye(4))
    game.world.players[0].camera = camera
    depth, view, projection = SourceEnv.camera_frame(game)
    assert depth.shape == (2, 2) and view.shape == projection.shape == (4, 4)
