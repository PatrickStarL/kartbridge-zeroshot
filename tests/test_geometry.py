"""Kart-frame geometry and the steering rule on it, checked without the simulator."""
import numpy as np
import pytest
import torch

from types import SimpleNamespace

from kartbridge.data.augment import Overlays, console_hud_drawing, mirror, vehicle_drawing
from kartbridge.data.logs import load_logs, split
from kartbridge.env.geometry import (GEOMETRY_SIZE, POINT_SCALE, SPEED_SCALE, centerline_pose, geometry_state,
                                   steering_action, to_kart_frame)

STEERING = [-1.0, -0.4, 0.0, 0.4, 1.0]


def test_a_point_straight_ahead_has_no_lateral_offset():
    points = to_kart_frame([[0., 12.]], location=[0., 2.], front=[0., 3.])
    assert points[0] == pytest.approx([0., 10.])


def test_lateral_is_positive_to_the_right_whatever_the_heading():
    facing_plus_z = to_kart_frame([[3., 10.]], location=[0., 0.], front=[0., 1.])
    facing_plus_x = to_kart_frame([[10., -3.]], location=[0., 0.], front=[1., 0.])
    assert facing_plus_z[0] == pytest.approx([3., 10.])
    assert facing_plus_x[0] == pytest.approx([3., 10.])


def test_steering_follows_the_side_of_the_aim_point():
    assert steering_action((0., 15.), STEERING) == 2
    assert steering_action((4., 15.), STEERING) > 2
    assert steering_action((-4., 15.), STEERING) < 2
    assert steering_action((-4., 15.), STEERING) == 4 - steering_action((4., 15.), STEERING)


def test_mirroring_flips_the_image_and_the_lateral_label_together():
    frames = torch.arange(2 * 12 * 3 * 4, dtype=torch.float32).reshape(2, 12, 3, 4)
    points = torch.tensor([[[2., 5.], [-1., 10.]], [[0.5, 5.], [3., 10.]]])
    generator = torch.Generator().manual_seed(0)
    flipped_frames, flipped_points = mirror(frames, points, generator)
    for sample in range(2):
        if torch.equal(flipped_frames[sample], frames[sample]):
            assert torch.equal(flipped_points[sample], points[sample])
        else:
            assert torch.equal(flipped_frames[sample], frames[sample].flip(-1))
            assert torch.equal(flipped_points[sample][:, 0], -points[sample][:, 0])
            assert torch.equal(flipped_points[sample][:, 1], points[sample][:, 1])


def square_track():
    """A 40 m square lap in the xz plane, 10 m per side, as four centerline segments at height 1."""
    corners = np.array([[0., 1., 0.], [0., 1., 10.], [10., 1., 10.], [10., 1., 0.], [0., 1., 0.]])
    nodes = np.stack([corners[:-1], corners[1:]], axis=1)
    distances = np.array([[0., 10.], [10., 20.], [20., 30.], [30., 40.]])
    return SimpleNamespace(path_nodes=nodes, path_distance=distances, path_width=np.full((4, 1), 6.))


def test_a_placed_start_sits_on_the_centerline_and_faces_down_the_road():
    position, yaw = centerline_pose(square_track(), 5.)
    assert position == pytest.approx([0., 1., 5.])
    assert yaw == pytest.approx(0.)
    position, yaw = centerline_pose(square_track(), 15.)
    assert position == pytest.approx([5., 1., 10.])
    assert yaw == pytest.approx(np.pi / 2)


def test_the_road_direction_wraps_at_the_finish_line():
    # One metre before the line, the direction is read two metres on: one metre into the next lap's first side.
    position, yaw = centerline_pose(square_track(), 39.)
    assert position == pytest.approx([1., 1., 0.])
    assert yaw == pytest.approx(-np.pi / 4)


def test_validation_frames_are_the_last_of_a_track_and_never_trained_on():
    train, validation = split(slice(3000, 6000))
    assert (train.start, train.stop) == (3000, 5550)
    assert (validation.start, validation.stop) == (5550, 6000)


@pytest.mark.parametrize('draw', [console_hud_drawing, vehicle_drawing])
def test_an_overlay_covers_the_same_share_of_a_280x150_frame_as_of_a_140x75_one(draw):
    small_mask, _ = draw(np.random.default_rng(3), 75, 140)
    large_mask, large_colour = draw(np.random.default_rng(3), 150, 280)
    assert large_mask.shape == (150, 280) and large_colour.shape == (3, 150, 280)
    assert large_mask.mean() == pytest.approx(small_mask.mean())


def test_frames_read_from_disk_are_the_stacks_held_in_memory(tmp_path):
    rng = np.random.default_rng(0)
    for track, count in (('first', 7), ('second', 5)):
        np.savez(tmp_path / f'{track}.npz', frame=rng.integers(0, 256, (count, 3, 4, 6), dtype=np.uint8),
                 depth=np.zeros((count, 4, 6), dtype=np.uint8), points=rng.normal(size=(count, 5, 2)),
                 episode=np.array([0, 0, 0, 1, 1, 1, 1][:count]), on_road=np.ones(count, dtype=bool))
    paths = {track: tmp_path / f'{track}.npz' for track in ('first', 'second')}
    held = load_logs(paths, history=4)
    on_disk = load_logs(paths, history=4, on_disk=True)
    rows = torch.tensor([11, 0, 7, 3, 8])
    assert torch.equal(on_disk[0][rows], held[0][rows])
    assert on_disk[0].shape == held[0].shape
    assert torch.equal(on_disk[1], held[1])
    assert on_disk[3] == held[3]


@pytest.mark.parametrize('draw', [console_hud_drawing, vehicle_drawing])
def test_an_overlay_covers_half_of_the_samples_at_one_place_in_every_frame_of_the_stack(draw):
    frames = torch.randint(0, 256, (200, 12, 75, 140)).float()
    overlays = Overlays(draw, np.random.default_rng(0), 75, 140, 'cpu', count=64)
    painted = overlays(frames, torch.Generator().manual_seed(0))
    changed = painted != frames
    stacks = painted.reshape(200, 4, 3, 75, 140)
    covered = changed.reshape(200, -1).any(1)
    assert 0.35 < covered.float().mean() < 0.65
    for sample in np.flatnonzero(covered.numpy()):
        place = changed[sample].reshape(4, 3, 75, 140).any(1).any(0)
        assert torch.equal(stacks[sample][:, :, place], stacks[sample][:1, :, place].expand(4, -1, -1))


def test_the_teacher_reads_the_road_points_ahead_and_then_its_speed():
    # A straight road along z, one node every 10 m; the kart on it, facing down it.
    z = np.arange(0., 200., 10.)
    ends = [np.stack([np.zeros_like(z), np.zeros_like(z), z + shift], 1) for shift in (0., 10.)]
    track = SimpleNamespace(path_distance=np.stack([z, z + 10.], 1), path_nodes=np.stack(ends, 1),
                            path_width=np.full((len(z), 2), 10.))
    env = SimpleNamespace(track=track, track_length=200.)
    info = {'raw_distance': 20., 'position': [0., 0., 20.], 'front': [0., 0., 21.], 'speed': 10.}
    state = geometry_state(env, info)
    assert len(state) == GEOMETRY_SIZE
    assert state[0:10:2] == pytest.approx(np.zeros(5))
    assert state[1:10:2] == pytest.approx(np.array([5., 10., 12.5, 20., 30.]) / POINT_SCALE)
    assert state[-1] == pytest.approx(10. / SPEED_SCALE)
