"""The contract's report: intervals redraw tracks, comparisons are paired (kartbridge.eval.report)."""
import json

import numpy as np
import pytest

from kartbridge.eval.report import difference, measures, outcomes, track_draws

INTERVAL = {'draws': 10000, 'seed': 0, 'level': 0.95}
DRAWS = track_draws(30, INTERVAL)


def run(rates):
    """30 tracks of 20 starts each; track i completes round(20 * rates[i]) starts, progress 1 when completed else 0.5."""
    completed = np.zeros((30, 20))
    for track, rate in enumerate(rates):
        completed[track, :round(20 * rate)] = 1
    return completed, np.where(completed == 1, 1., 0.5)


def width(bounds):
    return bounds[1] - bounds[0]


def test_when_the_starts_of_a_track_all_agree_the_interval_is_that_of_30_trials_not_of_600():
    all_or_nothing = measures(*run([1.] * 15 + [0.] * 15), DRAWS, 0.95)
    every_track_half = measures(*run([0.5] * 30), DRAWS, 0.95)
    assert all_or_nothing['completion_rate'] == every_track_half['completion_rate'] == 0.5
    # 30 independent trials at 0.5 give about +-0.18; 600 would give about +-0.04.
    assert width(all_or_nothing['completion_rate_interval']) == pytest.approx(2 * 1.96 * np.sqrt(0.25 / 30), abs=0.03)
    # Every track alike: any redraw of tracks gives the same score.
    assert width(every_track_half['completion_rate_interval']) == 0.


def test_a_gain_on_every_track_is_certain_however_much_the_tracks_differ():
    base = run(np.linspace(0, 0.9, 30))
    better = run(np.linspace(0, 0.9, 30) + 0.05)
    gap = difference(better, base, DRAWS, 0.95)
    assert gap['completed'] == 30
    # Paired on the same tracks, the gain does not depend on which tracks are drawn.
    assert gap['completion_rate_interval'] == pytest.approx([0.05, 0.05])
    assert measures(*base, DRAWS, 0.95)['completion_rate_interval'][1] > 0.5


def test_a_run_compared_with_itself_differs_by_nothing():
    base = run(np.linspace(0, 1, 30))
    gap = difference(base, base, DRAWS, 0.95)
    assert gap['completed'] == 0 and gap['completion_rate_interval'] == [0., 0.]
    assert gap['mean_progress_interval'] == [0., 0.]


def test_a_run_that_lacks_a_track_of_the_split_is_refused(tmp_path):
    episodes = [{'control': 'policy', 'completed': True, 'highest_progress': 1.0}] * 20
    (tmp_path / 'lighthouse.json').write_text(json.dumps({'episodes': episodes}))
    assert outcomes(tmp_path, ['lighthouse'])[0].sum() == 20
    with pytest.raises(FileNotFoundError):
        outcomes(tmp_path, ['lighthouse', 'hacienda'])
