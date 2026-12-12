"""A generated track is set by its number alone, and its centerline keeps the generator's own limits."""
import numpy as np

from kartbridge.procgen import v1


def test_the_same_track_number_writes_the_same_files_twice(tmp_path):
    for run in ('a', 'b'):
        v1.generate(7, str(tmp_path / run), name='proc_00007')
    first, second = (sorted((tmp_path / run / 'proc_00007').iterdir()) for run in ('a', 'b'))
    assert [path.name for path in first] == [path.name for path in second]
    assert {'track.xml', 'scene.xml', 'quads.xml', 'graph.xml', 'materials.xml'} <= {path.name for path in first}
    assert all(a.read_bytes() == b.read_bytes() for a, b in zip(first, second))


def test_a_centerline_is_a_closed_loop_without_tight_bends_or_near_crossings():
    for seed in range(5):
        centerline, length, width, kind = v1.make_centerline(np.random.default_rng(seed))
        assert kind in ('grid', 'radial') and 500 <= length <= 1600 and 7 <= width <= 14
        assert np.linalg.norm(centerline[0] - centerline[-1]) < 2.0
        assert v1.min_radius(centerline, 1.0) >= max(6.0, 0.5 * width + 1.5)
        assert v1.self_clearance(centerline, 1.0) >= 1.25 * width + 9.0
