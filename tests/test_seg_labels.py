"""The masks of a frame from geometry: road, the kart being driven, other karts, sky (kartbridge/env/seg_labels.py)."""
import numpy as np

from kartbridge.env.seg_labels import CLASSES, boxes, drivable, holds_road, labelled, project, unproject

TRACK = 0
SELF = 1
OTHER = 2
SKY = 3


class Kart:
    """What the label functions read of a pystk2 kart."""

    def __init__(self, location, front, size):
        self.location, self.front, self.size = location, front, size


def straight_road(width=8.):
    return np.array([[0., 0., 0.]]), np.array([[0., 0., 100.]]), np.array([width])


def test_a_point_inside_the_road_band_is_drivable_and_outside_it_is_not():
    inside = drivable(np.array([[0., 0., 50.], [3.9, 0., 50.], [4.1, 0., 50.], [0., 1.9, 50.],
                                [0., 2.1, 50.], [0., 0., 101.]]), *straight_road())
    assert inside.tolist() == [True, True, False, True, False, True]


def test_a_karts_box_holds_that_kart_and_no_other():
    here = Kart([0., 0., 0.], [0., 0., 1.], [1., 1., 2.])
    there = Kart([10., 0., 0.], [10., 0., 1.], [1., 1., 2.])
    points = np.array([[0., 0., 0.], [10., 0., 0.], [5., 0., 0.]])
    assert boxes(points, [here]).tolist() == [True, False, False]
    assert boxes(points, [there]).tolist() == [False, True, False]


def test_a_pixel_unprojected_and_projected_back_lands_on_itself():
    # The camera of these tests is the identity, so a pixel's world point is its normalised device coordinate.
    depth = np.full((4, 6), 0.5)
    points = unproject(depth, np.eye(4), np.eye(4))
    assert project(points[2 * 6 + 3], np.eye(4), np.eye(4), (4, 6)) == (3, 2)


def test_the_road_is_what_is_not_a_kart_and_not_the_sky():
    depth = np.full((2, 2), 0.5)
    depth[0, 0] = 1.0                       # the far plane, the sky
    masks = labelled(depth, np.eye(4), np.eye(4), straight_road(width=20.), [])
    assert masks.shape == (len(CLASSES), 2, 2)
    assert masks[TRACK].tolist() == [[0, 255], [255, 255]]
    assert masks[SKY, 0, 0] == 255


def test_a_log_whose_masks_lose_the_road_the_kart_drove_on_is_not_held():
    assert holds_road(0.419, 0.87)              # a frame on the road always sees some of it
    assert holds_road(0.196, 0.79)              # a tunnel, little road in view
    assert not holds_road(0.003, 0.84)          # old-star-track: the geometry is not in the depth buffer
    assert not holds_road(0.006, 0.91)          # aquadromo: the buffer holds the seabed, not the water
    assert holds_road(0.001, 0.30)              # a log that spent most of its frames off the road is not judged


def test_the_driven_kart_keeps_a_plane_of_its_own_apart_from_the_others():
    depth = np.full((2, 2), 0.5)
    # Pixels of the identity camera: (-0.5, 0.5) is the first, (0.5, -0.5) the last.
    driven = Kart([-0.5, 0.5, 0.], [-0.5, 0.5, 1.], [3., 3., 3.])
    opponent = Kart([0.5, -0.5, 0.], [0.5, -0.5, 1.], [3., 3., 3.])
    masks = labelled(depth, np.eye(4), np.eye(4), straight_road(width=20.), [driven, opponent])
    assert masks[SELF, 0, 0] == 255 and masks[OTHER, 0, 0] == 0
    assert masks[OTHER, 1, 1] == 255 and masks[SELF, 1, 1] == 0
    # No pixel is in two classes at once.
    assert masks.sum(0).max() <= 255
