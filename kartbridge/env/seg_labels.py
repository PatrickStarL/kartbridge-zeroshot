"""The masks of a frame, from geometry: the road, the kart being driven, the other karts, the sky.

pystk2 0.7.4 gives no instance labels, but gives the depth buffer, the centerline with its widths, every kart's pose
and, with the four-line camera patch (pystk_cpp/state.cpp, PyPlayer::update), the camera's matrices. Every pixel is
unprojected and placed:

  sky    the depth buffer at the far plane
  self   inside the oriented box of the kart being driven (`karts[0]`)
  other  inside the box of any other kart
  track  within half the road width of a centerline segment near the kart, in the segment's height band, and not a
         kart and not the sky
  (nothing)  the rest, the background

The kart being driven keeps its own plane because that is a pose signal of its own: it is always at the bottom of
the frame, and a reader trained where it shares a plane with opponents loses it.

`KART_MARGIN_M`, `KART_BELOW_M` and `KART_UP` grow a kart's box the way experiments/masks_and_depth_stk15 found them, against
the old game's instance labels.
"""
import numpy as np

CLASSES = ('track', 'self', 'other', 'sky')
UNUSABLE_ROAD = 0.05    # the share of a log's pixels its road plane must hold when the kart was on the road
SKY_DEPTH = 0.9999
KART_MARGIN_M = 0.25
KART_BELOW_M = 0.4
KART_UP = 2.0
VERTICAL_M = 2.0


def segments(track):
    """A pystk2 Track -> the start, the end and the width of every centerline segment."""
    nodes = np.asarray(track.path_nodes, dtype=np.float64)
    widths = np.asarray(track.path_width, dtype=np.float64)[:, 0]
    return nodes[:, 0], nodes[:, 1], widths


def near(starts, ends, widths, kart, radius):
    """The segments within `radius` of the kart's place in the ground plane, whose band can hold a visible pixel."""
    here = np.asarray(kart, dtype=np.float64)[[0, 2]]
    distance = np.minimum(np.linalg.norm(starts[:, [0, 2]] - here, axis=1),
                          np.linalg.norm(ends[:, [0, 2]] - here, axis=1))
    keep = distance < radius
    return starts[keep], ends[keep], widths[keep]


def holds_road(road_share, on_road):
    """Whether a collected log's road plane holds the road the log's own `on_road` says the kart drove on.

    The road comes from the depth buffer, and the depth buffer does not always hold the road. On old-star-track the
    track's geometry is not written into it at all: 81% of the pixels read the far plane, so the road is labelled
    sky. On aquadromo the road is a transparent water surface and the buffer holds the seabed 16 m below it, outside
    the road's height band. Both are properties of those tracks' materials, and no threshold recovers the road from
    either, so a collection says so and the learners leave the track out rather than train on masks that contradict
    the frames.
    """
    if on_road <= 0.5:
        return True     # the kart spent too much of the log off the road for its masks to be judged on the road
    return road_share >= UNUSABLE_ROAD


def unproject(depth, view, projection):
    """(h, w) depths -> (h * w, 3) world points, the depth buffer read as [-1, 1] (STK's convention)."""
    height, width = depth.shape
    u, v = np.meshgrid((np.arange(width) + 0.5) / width * 2 - 1, 1 - (np.arange(height) + 0.5) / height * 2)
    z = 2 * np.asarray(depth, dtype=np.float64) - 1
    ndc = np.stack([u, v, z, np.ones_like(z)], -1).reshape(-1, 4)
    world = ndc @ np.linalg.inv(np.asarray(view, dtype=np.float64) @ np.asarray(projection, dtype=np.float64))
    return world[:, :3] / world[:, 3:4]


def project(point, view, projection, shape):
    """A world point -> the pixel it falls on, as (x, y); used to check a kart lands on its own mask."""
    clip = np.append(np.asarray(point, dtype=np.float64), 1.0) @ view @ projection
    ndc = clip[:3] / clip[3]
    height, width = shape
    return int((ndc[0] + 1) / 2 * width), int((1 - ndc[1]) / 2 * height)


def drivable(points, starts, ends, widths):
    """(N, 3) world points -> bool: inside the road band of the nearest centerline segment in the ground plane.

    The squared distance to a segment is written out in its scalar form, ||p-a||^2 + t^2|d|^2 - 2t(p.d - a.d), so that
    every step is a (points, segments) matrix of float32 and no (points, segments, 3) array is ever built: at 320x180
    the broadcast form was 300 ms a frame, this one is a few tens.
    """
    a = starts[:, [0, 2]].astype(np.float32)
    d = (ends[:, [0, 2]] - starts[:, [0, 2]]).astype(np.float32)
    length2 = np.maximum((d * d).sum(1), 1e-6).astype(np.float32)
    a_dot_d = (a * d).sum(1)
    a2 = (a * a).sum(1)
    low = starts[:, 1].astype(np.float32)
    rise = (ends[:, 1] - starts[:, 1]).astype(np.float32)
    half_width = (widths.astype(np.float32) / 2) ** 2
    p = points[:, [0, 2]].astype(np.float32)
    p2 = (p * p).sum(1).astype(np.float32)
    height = points[:, 1].astype(np.float32)
    inside = np.zeros(len(points), dtype=bool)
    for chunk in range(0, len(points), 4096):
        block = p[chunk:chunk + 4096]
        u = block @ d.T - a_dot_d
        t = np.clip(u / length2, 0, 1)
        distance = p2[chunk:chunk + 4096, None] + a2 - 2 * (block @ a.T) + t * t * length2 - 2 * t * u
        # A segment whose band does not hold the point's height cannot be the one the pixel belongs to.
        distance += np.where(np.abs(height[chunk:chunk + 4096, None] - (low + t * rise)) < VERTICAL_M, 0., np.inf)
        best = distance.argmin(1)
        inside[chunk:chunk + 4096] = distance[np.arange(len(best)), best] <= half_width[best]
    return inside


def boxes(points, karts):
    """(N, 3) points -> bool: inside the grown oriented box of any of `karts` (location, front, size)."""
    inside = np.zeros(len(points), dtype=bool)
    for kart in karts:
        location = np.asarray(kart.location, dtype=np.float64)
        forward = np.asarray(kart.front, dtype=np.float64) - location
        forward[1] = 0
        forward /= max(np.linalg.norm(forward), 1e-9)
        right = np.cross([0., 1., 0.], forward)
        width, height, length = (float(x) for x in kart.size)
        offset = points - location
        inside |= ((np.abs(offset @ right) <= width / 2 + KART_MARGIN_M)
                   & (np.abs(offset @ forward) <= length / 2 + KART_MARGIN_M)
                   & (offset[:, 1] >= -KART_BELOW_M) & (offset[:, 1] <= height * KART_UP + KART_MARGIN_M))
    return inside


def labelled(depth, view, projection, segs, karts):
    """One frame's masks: (4, h, w) uint8, one plane per class in `CLASSES`, 255 where the class holds.

    `karts` is every kart of the race with `karts[0]` the one being driven; `segs` are the segments near it
    (`near`). A frame without opponents has an empty `other` plane, which is the honest reading.
    """
    height, width = depth.shape
    points = unproject(depth, view, projection)
    sky = np.asarray(depth) >= SKY_DEPTH
    driven = boxes(points, karts[:1]).reshape(height, width) & ~sky
    others = np.zeros(len(points), dtype=bool) if len(karts) < 2 else boxes(points, karts[1:])
    others = others.reshape(height, width) & ~sky & ~driven
    road = drivable(points, *segs).reshape(height, width) & ~sky & ~driven & ~others
    masks = np.zeros((len(CLASSES), height, width), dtype=np.uint8)
    for plane, cells in zip(masks, (road, driven, others, sky)):
        plane[cells] = 255
    return masks
