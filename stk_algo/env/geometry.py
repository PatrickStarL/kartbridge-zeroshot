"""Road geometry ahead of the kart in the kart's own frame, and a steering rule on it.

The geometry comes from the simulator's centerline, so it is privileged: a label for
training or an oracle for comparison, never a test-time policy input.
"""
import numpy as np

# Metres along the centerline, measured from the kart's current track position. The road labels of every log
# depend on these; changing them means collecting the data again.
LOOKAHEADS = (5., 10., 12.5, 20., 30.)
# The point the steering rule aims at: 12.5 m is the lookahead of pursuit.py at cruise speed (8 + 0.3 * 15).
AIM_INDEX = 2
WHEELBASE = 2.5
# The kart's maximum steering angle at cruise speed; it is larger only below that speed.
CRUISE_MAX_STEER = 0.097
# Road points are given in units of 10 m and the speed in units of 20 m/s, so that every entry is of order one.
POINT_SCALE = 10.
SPEED_SCALE = 20.
# The state a teacher policy reads: the road points of LOOKAHEADS, then the speed.
GEOMETRY_SIZE = 2 * len(LOOKAHEADS) + 1


def centerline(track):
    """Track distance, world position and road width of the centerline nodes, closed at the finish line."""
    starts = np.asarray(track.path_distance)[:, 0]
    order = np.argsort(starts)
    distances, unique = np.unique(starts[order], return_index=True)
    points = np.asarray(track.path_nodes)[:, 0][order][unique]
    widths = np.asarray(track.path_width)[:, 0][order][unique]
    last = int(np.argmax(np.asarray(track.path_distance)[:, 1]))
    distances = np.append(distances, np.asarray(track.path_distance)[last, 1])
    points = np.vstack([points, np.asarray(track.path_nodes)[last, 1]])
    widths = np.append(widths, widths[-1])
    return distances, points, widths


def centerline_pose(track, distance):
    """World position on the centerline at a track distance, and the yaw of the road direction there."""
    distances, points, _ = centerline(track)
    # Two metres further on, to read the direction; wrapped at the finish line.
    along = np.array([distance, (distance + 2.) % distances[-1]])
    position, ahead = np.stack([np.interp(along, distances, points[:, axis]) for axis in range(3)], axis=1)
    return position, float(np.arctan2(ahead[0] - position[0], ahead[2] - position[2]))


def to_kart_frame(points, location, front):
    """World xz points -> (lateral, forward) in metres; lateral is positive to the kart's right."""
    heading = np.asarray(front, dtype=np.float64) - np.asarray(location, dtype=np.float64)
    heading = heading / np.linalg.norm(heading)
    offsets = np.asarray(points, dtype=np.float64) - np.asarray(location, dtype=np.float64)
    lateral = offsets[:, 0] * heading[1] - offsets[:, 1] * heading[0]
    forward = offsets @ heading
    return np.stack([lateral, forward], axis=1)


def road_ahead(env, info, lookaheads=LOOKAHEADS):
    """Centerline points at the given distances ahead, as (lateral, forward) rows."""
    distances, points, _ = centerline(env.track)
    targets = (info['raw_distance'] + np.asarray(lookaheads)) % env.track_length
    world = np.stack([np.interp(targets, distances, points[:, axis]) for axis in (0, 2)], axis=1)
    location = np.asarray(info['position'])[[0, 2]]
    front = np.asarray(info['front'])[[0, 2]]
    return to_kart_frame(world, location, front)


def center_offset(env, info):
    """Distance of the kart from the centerline, as a share of half the road width there: 0 in the middle, 1 at the edge."""
    distances, points, widths = centerline(env.track)
    along = info['raw_distance'] % env.track_length
    nearest = np.array([np.interp(along, distances, points[:, axis]) for axis in (0, 2)])
    half_width = np.interp(along, distances, widths) / 2
    return float(np.linalg.norm(nearest - np.asarray(info['position'])[[0, 2]]) / half_width)


def geometry_state(env, info):
    """The privileged state a teacher reads: the road ahead, as a road model predicts it from frames, and the speed.

    Only the road up to 30 m ahead, which the camera shows, so that a model reading frames can know what the
    teacher knew.
    """
    road = road_ahead(env, info).ravel() / POINT_SCALE
    state = np.concatenate([road, [info['speed'] / SPEED_SCALE]]).astype(np.float32)
    # About one position in 80,000 on the add-on tracks gives road points that are not finite.
    return np.nan_to_num(state, nan=0., posinf=0., neginf=0.)


def steering_action(aim, steering, max_steer_angle=CRUISE_MAX_STEER):
    """Pure pursuit toward one kart-frame point, quantized to the available steering levels."""
    lateral, forward = aim
    angle = np.arctan2(lateral, forward)
    desired = np.arctan2(2 * WHEELBASE * np.sin(angle), max(1., float(np.hypot(lateral, forward))))
    steer = float(np.clip(desired / max_steer_angle, -1, 1))
    return int(np.argmin(np.abs(np.asarray(steering) - steer)))
