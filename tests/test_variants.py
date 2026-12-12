"""Kart variants, the odometry's motion labels and the stand-ins of another game, checked without the simulator."""
import importlib.util
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import torch

from kartbridge.env.geometry import to_kart_frame
from kartbridge.eval.standins import EDITS
from kartbridge.models.odometry import integrate, motion_labels

spec = importlib.util.spec_from_file_location('physics_variants',
                                              Path(__file__).parent.parent / 'tools/setup/physics_variants.py')
physics_variants = importlib.util.module_from_spec(spec)
spec.loader.exec_module(physics_variants)


def test_a_variant_scales_the_turn_radius_power_and_top_speed_of_its_type():
    medium = ElementTree.fromstring(
        '<characteristic name="medium"><turn radius="0:2.3 25:17.25" /><engine power="*0.875" max-speed="*1" />'
        '<mass value="*0.75" /></characteristic>')
    variant = physics_variants.scaled_type(medium, 'tux_v00', {'turn_radius': 2., 'engine_power': 0.5, 'max_speed': 1.2})
    assert variant.get('name') == 'tux_v00'
    assert variant.find('turn').get('radius') == '0:4.6 25:34.5'
    assert variant.find('engine').get('power') == '*0.4375'
    assert variant.find('engine').get('max-speed') == variant.find('engine').get('generic-max-speed') == '*1.2'
    assert medium.find('turn').get('radius') == '0:2.3 25:17.25'


def test_integrated_motion_labels_give_the_pose_in_the_first_frame():
    # A kart on a circle of 20 m, turning right at 1.4 m per decision, with the y axis up as in the game.
    angles = np.arange(12) * 0.07
    position = np.stack([20 * (1 - np.cos(angles)), np.zeros_like(angles), 20 * np.sin(angles)], axis=1)
    front = position + np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=1)
    data = {'position': position, 'front': front, 'speed': np.full(12, 14.), 'episode': np.zeros(12, dtype=int)}
    labels, valid = motion_labels(data)
    assert not valid[0] and valid[1:].all()
    assert labels[1:, 2] == pytest.approx(0.07, abs=1e-6)
    forward, right, turn = integrate(labels[1:, :3])
    expected = to_kart_frame(position[[-1], :][:, [0, 2]], position[0, [0, 2]], front[0, [0, 2]])[0]
    assert (right, forward) == pytest.approx(tuple(expected), abs=1e-6)
    assert turn == pytest.approx(0.07 * 11)


@pytest.mark.parametrize('edit', ['image 8 rows up', 'hud', 'mkw: 8 rows up, vehicle, hud'])
def test_a_stand_in_changes_a_280x150_frame_as_it_changes_the_140x75_frame_it_scales_up(edit):
    small = torch.randint(0, 256, (2, 12, 75, 140), dtype=torch.uint8)
    large = small.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
    edited_small = EDITS[edit](small)
    edited_large = EDITS[edit](large)
    assert torch.equal(edited_large, edited_small.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3))
