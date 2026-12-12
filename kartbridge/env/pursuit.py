"""Pure pursuit on the simulator's centerline; privileged, so never a policy input."""
import numpy as np


def pursuit(env, info, lookahead, wheelbase):
    """Steer toward the centerline point `lookahead` metres ahead, using the policy's own steering levels."""
    distances = np.asarray(env.track.path_distance)[:, 0]
    points = np.asarray(env.track.path_nodes)[:, 0]
    order = np.argsort(distances)
    distances, unique = np.unique(distances[order], return_index=True)
    points = points[order][unique]
    target_distance = (info['raw_distance'] + lookahead) % env.track_length
    target = np.array([np.interp(target_distance, distances, points[:, axis]) for axis in (0, 2)])
    location = np.asarray(info['position'])[[0, 2]]
    heading = np.asarray(info['front'])[[0, 2]] - location
    direction = target - location
    angle = np.arctan2(heading[1] * direction[0] - heading[0] * direction[1], heading @ direction)
    desired = np.arctan2(2 * wheelbase * np.sin(angle), max(1, np.linalg.norm(direction)))
    max_steer = float(env.world.karts[0].max_steer_angle)
    steer = float(np.clip(desired / max(max_steer, .01), -1, 1))
    action = int(np.argmin(abs(np.asarray(env.config['steering']) - steer)))
    return action, {'requested_steer': steer, 'heading_error': float(angle),
                    'max_steer_angle': max_steer, 'target': target.tolist()}
