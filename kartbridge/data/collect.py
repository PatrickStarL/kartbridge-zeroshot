"""Collect one kind of the contract's labelled frames on the tracks of a split (configs/contract/dataset.json).

A kind fixes who drives (pure pursuit on the true road with random steering bursts, the kart put down again and again
off the line, or a pipeline of road models and the teacher), how many frames each track gets, and which karts,
action delays and opponents appear. Every log holds one frame per row with the road ahead, whether the kart is on
the road, the action, the reward parts, how the transition ended and the kart's pose: labels and logs, never inputs.

uv run python -m kartbridge.data.collect --kind rule --split train
uv run python -m kartbridge.data.collect --kind rule --tracks lighthouse zengarden --root runs/data/quick
"""
import argparse
import os
from pathlib import Path
import zlib

import cv2
import numpy as np

from ..contract import ROOT, karts, load, log_path, tracks as split_tracks
from ..env.geometry import LOOKAHEADS, centerline, road_ahead
from ..env.pursuit import pursuit
from ..env.seg_labels import CLASSES as SEG_CLASSES, holds_road, labelled, near
from ..env.source import PLACEMENT_DRAWS, PLACEMENT_HOP, PlacementError, SourceEnv
from ..runtime import load_config
from .logs import COMPLETED, FAILED, REWARD_PARTS, TIME_LIMIT

# Each episode starts this lap fraction after the previous one. The golden ratio spreads any number of
# starts evenly over the lap; with every start at the grid, most frames came from the first quarter.
# A start that the track refuses is skipped.
START_STRIDE = 0.618
# Chance per step of starting a burst of one random action, and the burst length in steps.
# The bursts push the kart off the centerline so that the labels cover recovery states.
BURST_CHANCE = 0.05
BURST_STEPS = (3, 10)
# Scattered collection (collect_scattered): frames recorded per placement, how far off the centerline (a share of half
# the road width), how far the kart is turned from the road, and its speed when it is put down.
PLACED_FRAMES = 10
PLACED_LATERAL_SHARE = 0.9
PLACED_HEADING_DEG = 40.
PLACED_SPEED = (6., 18.)
# Placements stay this far before the end of the race's second lap.
PLACED_END_MARGIN_M = 30.


def rule_action(env, info):
    """Pure pursuit on the true road, aiming further ahead the faster the kart goes."""
    return pursuit(env, info, 8. + .3 * abs(info['speed']), 2.5)[0]


# How far from the kart the centerline segments that can hold a visible pixel are searched for the mask labels: the
# same 250 m experiments/masks_and_depth_stk15 collected its masks with, so that the two collections label alike.
SEGMENT_RADIUS_M = 250.


def new_log(steps, source):
    """The arrays of a log of `steps` rows; `seg` only when the kind collects the masks (source.seg)."""
    log = {'frame': np.zeros((steps, 3, source['height'], source['width']), dtype=np.uint8),
            'points': np.zeros((steps, len(LOOKAHEADS), 2), dtype=np.float32),
            'episode': np.zeros(steps, dtype=np.int32), 'on_road': np.zeros(steps, dtype=bool),
            'lap_fraction': np.zeros(steps, dtype=np.float32), 'action': np.zeros(steps, dtype=np.int64),
            'reward_parts': np.zeros((steps, len(REWARD_PARTS)), dtype=np.float32),
            'ended': np.zeros(steps, dtype=np.uint8), 'valid': np.zeros(steps, dtype=bool),
            # The kart's pose and which kart with which delay: labels for the odometry, never an input.
            'position': np.zeros((steps, 3), dtype=np.float32), 'front': np.zeros((steps, 3), dtype=np.float32),
            'speed': np.zeros(steps, dtype=np.float32), 'kart': np.zeros(steps, dtype='<U32'),
            'action_delay': np.zeros(steps, dtype=np.int8), 'opponents': np.zeros(steps, dtype=np.int8),
            # What a banana left on the kart (BOMB, ANVIL, PARACHUTE or NOTHING): such frames show it.
            'attachment': np.zeros(steps, dtype='<U16')}
    if source.get('seg'):
        # The masks of kartbridge.env.seg_labels: one plane per class, in its order, 255 where the class holds.
        log['seg'] = np.zeros((steps, len(SEG_CLASSES), source['height'], source['width']), dtype=np.uint8)
    return log


def record_frame(log, row, env, observation, info, episode):
    """Everything a log keeps of one frame, before the action taken in it."""
    log['frame'][row] = observation[-3:]
    log['points'][row] = road_ahead(env, info)
    log['episode'][row] = episode
    log['on_road'][row] = info['is_on_road']
    log['lap_fraction'][row] = info['raw_distance'] / env.track_length % 1
    for key in ('position', 'front', 'speed', 'kart', 'action_delay', 'opponents', 'attachment'):
        log[key][row] = info[key]
    if 'seg' in log:
        # Every kart of the race, the one being driven first; the depth and the camera are of this frame.
        depth, view, projection = env.camera_frame()
        starts, ends, widths = env.seg_segments()
        karts_now = env.world.karts
        masks = labelled(depth, view, projection,
                         near(starts, ends, widths, karts_now[0].location, SEGMENT_RADIUS_M), karts_now)
        height, width = log['seg'].shape[-2:]
        if masks.shape[-2:] != (height, width):
            # Area averaging, as experiments/masks_and_depth_stk15 shrank its masks: a pixel on an edge holds the share of
            # each class that covers it, not one class of the two.
            masks = np.stack([np.round(cv2.resize(plane.astype(np.float32) / 255, (width, height),
                                                 interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
                              for plane in masks])
        log['seg'][row] = masks


def record_step(log, row, action, info):
    """What a log keeps of the transition from one frame: the action, its reward parts and how it ended."""
    log['action'][row] = action
    log['reward_parts'][row] = [info['reward_components'][part] for part in REWARD_PARTS]
    log['valid'][row] = info['valid_transition']
    if info['end_reason'] == 'time_limit':
        log['ended'][row] = TIME_LIMIT
    elif info['end_reason'] is not None:
        log['ended'][row] = COMPLETED if info['end_reason'] == 'completed' else FAILED


def collect(env, config, track, steps, rng, drive=None):
    """Frames from placed starts that follow the golden-ratio stride; an episode runs until it ends.

    `drive(observation)` picks the action between random bursts; by default pure pursuit on the true road."""
    source = config['source']
    log = new_log(steps, source)
    episode = burst_left = 0
    burst_action = 0
    start = rng.random()
    refused = 0

    def reset():
        nonlocal start, refused
        for _ in range(PLACEMENT_DRAWS):
            start = (start + START_STRIDE) % 1
            try:
                return env.reset(seed=int(rng.integers(2 ** 31)), options={'track': track, 'start_fraction': start})
            except PlacementError:
                refused += 1
        raise RuntimeError(f'{track}: no placed start in {PLACEMENT_DRAWS} draws')

    observation, info = reset()
    for count in range(steps):
        record_frame(log, count, env, observation, info, episode)
        if burst_left == 0 and rng.random() < BURST_CHANCE:
            burst_left = int(rng.integers(*BURST_STEPS))
            burst_action = int(rng.integers(len(source['steering'])))
        if burst_left > 0:
            action = burst_action
            burst_left -= 1
        else:
            action = drive(observation) if drive else rule_action(env, info)
        observation, _, terminated, truncated, info = env.step(action)
        record_step(log, count, action, info)
        if terminated or truncated:
            episode += 1
            burst_left = 0
            observation, info = reset()
    return {**log, 'refused_starts': refused, 'track_length': env.track_length}


def collect_scattered(env, config, track, steps, rng):
    """Labelled frames from many short stretches: within one race the kart is put down again and again further along
    the lap, off the centerline, turned away from the road and already moving (SourceEnv.relocate), then driven for
    PLACED_FRAMES decisions by pure pursuit with the random bursts of `collect`. Each stretch is its own episode, so
    no frame stack mixes two places. Same arrays as `collect`; `refused_starts` counts refused placements too."""
    source = config['source']
    log = new_log(steps, source)
    count = episode = refused = 0
    places = -(-steps // PLACED_FRAMES)
    while count < steps:
        # A race from a placed start at a random lap fraction; its two laps leave room for every placement.
        for _ in range(PLACEMENT_DRAWS):
            try:
                observation, info = env.reset(seed=int(rng.integers(2 ** 31)),
                                              options={'track': track, 'start_fraction': float(rng.random())})
                break
            except PlacementError:
                refused += 1
        else:
            raise RuntimeError(f'{track}: no placed start in {PLACEMENT_DRAWS} draws')
        distances, _, widths = centerline(env.track)
        end = 2 * env.track_length - PLACED_END_MARGIN_M
        targets = np.sort(rng.uniform(info['raw_distance'] + PLACEMENT_HOP, end, places))
        for target in targets:
            if count >= steps:
                break
            target = max(float(target), info['raw_distance'] + PLACEMENT_HOP)
            if target > end:
                break
            half_width = float(np.interp(target % env.track_length, distances, widths)) / 2
            lateral = rng.uniform(-PLACED_LATERAL_SHARE, PLACED_LATERAL_SHARE) * half_width
            heading = np.radians(rng.uniform(-PLACED_HEADING_DEG, PLACED_HEADING_DEG))
            speed = rng.uniform(*PLACED_SPEED)
            try:
                observation, info = env.relocate(target, lateral, heading, speed)
            except PlacementError:
                refused += 1
                continue
            burst_left = 0
            burst_action = 0
            for _ in range(PLACED_FRAMES):
                record_frame(log, count, env, observation, info, episode)
                if burst_left == 0 and rng.random() < BURST_CHANCE:
                    burst_left = int(rng.integers(*BURST_STEPS))
                    burst_action = int(rng.integers(len(source['steering'])))
                if burst_left > 0:
                    action = burst_action
                    burst_left -= 1
                else:
                    action = rule_action(env, info)
                observation, _, terminated, truncated, info = env.step(action)
                record_step(log, count, action, info)
                count += 1
                if terminated or truncated or count >= steps:
                    break
            episode += 1
    return {**log, 'refused_starts': refused, 'track_length': env.track_length}


def pipeline_driver(collector):
    """The drive of a collector of dataset.json: its road models and teacher, at a constant speed or the odometry's."""
    # Imported here: the pipeline loads road models, which a collection by the rule never needs.
    from ..pipeline.reader import Pipeline
    paths = [ROOT / path for path in collector['road_models']]
    odometry = ROOT / collector['odometry'] if 'odometry' in collector else None
    pipeline = Pipeline(paths, ROOT / collector['teacher'], collector['mirror'], odometry, collector.get('speed'))
    return pipeline.action


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--kind', required=True, help='A kind of frames of configs/contract/dataset.json')
    parser.add_argument('--split', help="One of the kind's splits; default: all of them")
    parser.add_argument('--tracks', nargs='+', help='These tracks instead of a split, e.g. for a quick check')
    parser.add_argument('--root', type=Path,
                        help="Where the logs go, as <root>/<kind>/<track>.npz; default: the dataset's root")
    parser.add_argument('--width', type=int,
                        help="Frame width, for a reference recipe at another size; default: the dataset's")
    parser.add_argument('--height', type=int, help="Frame height; default: the dataset's")
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument('--seg', action='store_true',
                       help='Write the four mask planes of kartbridge.env.seg_labels beside the frames; needs the '
                            'pystk2 camera patch (tools/setup/build_pystk2_camera.sh), or the collection stops at the '
                            'first frame')
    masks.add_argument('--without-masks', action='store_true',
                       help="Write no masks, even for a kind that asks for them: a collection on uv.lock's official "
                            'pystk2 wheel, which exposes no camera, laid out as release v1')
    args = parser.parse_args()
    dataset = load('dataset')
    kind = dataset['kinds'][args.kind]
    if args.tracks:
        names = args.tracks
    elif args.split:
        if args.split not in kind['splits']:
            parser.error(f'{args.kind} is collected on {kind["splits"]}, not on {args.split}')
        names = split_tracks(args.split)
    else:
        names = [track for split in kind['splits'] for track in split_tracks(split)]
    # The environment of every collection: the reward parts, the end conditions and the steering levels of
    # dataset.json's environment config, the frames and the game data of the dataset.
    config = load_config(ROOT / dataset['environment_config'], device='cpu')
    source = config['source']
    source['asset_root'] = str(ROOT / dataset['asset_root'])
    source['width'] = args.width or dataset['frame']['width']
    source['height'] = args.height or dataset['frame']['height']
    source['karts'] = karts(kind['karts'])
    source['action_delay'] = kind['action_delays']
    source['opponents'] = kind['opponents']
    # A kind of dataset.json may ask for the masks; --seg turns them on for a kind that does not, a check, and
    # --without-masks turns them off where the game exposes no camera.
    source['seg'] = bool(args.seg or kind.get('seg')) and not args.without_masks
    drive = None
    if kind['driver'] not in ('rule', 'scatter'):
        drive = pipeline_driver(dataset['collectors'][kind['driver']])
    env = SourceEnv(source)
    try:
        for track in names:
            path = log_path(args.kind, track, args.root)
            path.parent.mkdir(parents=True, exist_ok=True)
            # A collection cut off by a crashing track is started again; the tracks already written are kept.
            if path.exists():
                continue
            # Seeded per track, so a track's data does not depend on which other tracks are collected.
            rng = np.random.default_rng([dataset['seed'], zlib.crc32(track.encode())])
            if kind['driver'] == 'scatter':
                data = collect_scattered(env, config, track, kind['frames'], rng)
            else:
                data = collect(env, config, track, kind['frames'], rng, drive)
            # Written in full and flushed to disk before it takes its name: a log that exists is never cut off by
            # a machine that restarts, so a collection started again can skip it.
            temporary = path.with_suffix('.npz.tmp')
            with open(temporary, 'wb') as file:
                np.savez(file, **data)
                file.flush()
                os.fsync(file.fileno())
            temporary.rename(path)
            frames = len(data['episode'])
            quarters = np.bincount((data['lap_fraction'] * 4).astype(int), minlength=4) / frames
            print(f'{track}: {frames} frames, {int(data["episode"].max()) + 1} episodes, '
                  f'{data["on_road"].mean():.1%} on road, share per lap quarter {np.round(quarters, 2).tolist()}, '
                  f'{data["refused_starts"]} starts refused', flush=True)
            if 'seg' in data and not holds_road(float((data['seg'][:, 0].astype(np.float32) / 255).mean()),
                                               float(data['on_road'].mean())):
                print(f'{track}: the depth buffer holds no road under the kart, so these masks contradict the '
                      f'frames; a segmenter leaves the track out (seg_labels.holds_road)', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
