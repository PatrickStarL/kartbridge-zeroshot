"""Check a collection of one kind of the contract's frames against configs/contract/dataset.json.

Every track of the kind's splits must have a log; every log must hold the kind's number of frames at the dataset's
frame size, with the karts, action delays and opponents of the kind and the arrays that methods read. These rules
fail the check. Beside them the report gives, per log, what a reader of the data should know but the contract sets
no limit on: the share of frames on the road, the share in each quarter of the lap, the refused starts, the rows
whose road label is not finite (training leaves them out) and the frames with a banana's attachment on the kart.

uv run python -m kartbridge.data.check --kind rule --output runs/data/contract/rule.check.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..contract import karts, load, log_path, tracks
from ..env.geometry import LOOKAHEADS
from ..env.seg_labels import CLASSES as SEG_CLASSES

# The arrays every log of kartbridge.data.collect holds, and what reads them: the road models (frame, points, episode,
# on_road), the offline testbed (action, reward_parts, ended, valid, track_length), the odometry (position, front,
# speed) and the reports (lap_fraction, kart, action_delay, attachment, refused_starts).
ARRAYS = ('frame', 'points', 'episode', 'on_road', 'lap_fraction', 'action', 'reward_parts', 'ended', 'valid',
          'position', 'front', 'speed', 'kart', 'action_delay', 'opponents', 'attachment', 'refused_starts',
          'track_length')
# The masks are in a log only when its kind collects them (`seg: true` in dataset.json).
SEG = 'seg'


def check_log(data, kind, frame):
    """The rules one log breaks (a list of sentences, empty when it passes) and its coverage."""
    broken = []
    expected = list(ARRAYS) + ([SEG] if kind.get('seg') else [])
    missing = [name for name in expected if name not in data.files]
    if missing:
        return [f'arrays missing: {missing}'], {}
    rows = len(data['episode'])
    if rows != kind['frames']:
        broken.append(f'{rows} frames, the kind has {kind["frames"]}')
    if data['frame'].shape[1:] != (3, frame['height'], frame['width']):
        broken.append(f'frames of {data["frame"].shape[1:]}, the dataset has (3, {frame["height"]}, {frame["width"]})')
    if data['points'].shape[1:] != (len(LOOKAHEADS), 2):
        broken.append(f'road labels of {data["points"].shape[1:]}')
    allowed_karts = set(karts(kind['karts']) or ['tux'])
    if not set(data['kart'].tolist()) <= allowed_karts:
        broken.append(f'karts outside the kind: {sorted(set(data["kart"].tolist()) - allowed_karts)}')
    if not set(data['action_delay'].tolist()) <= set(kind['action_delays']):
        broken.append(f'action delays outside the kind: {sorted(set(data["action_delay"].tolist()))}')
    if set(data['opponents'].tolist()) != {kind['opponents']}:
        broken.append(f'opponents {sorted(set(data["opponents"].tolist()))}, the kind has {kind["opponents"]}')
    if SEG in data.files:
        planes = data[SEG]
        if planes.shape[1:] != (len(SEG_CLASSES), frame['height'], frame['width']):
            broken.append(f'masks of {planes.shape[1:]}, the dataset has '
                          f'({len(SEG_CLASSES)}, {frame["height"]}, {frame["width"]})')
        elif int(planes.sum(1).max()) > 255 + len(SEG_CLASSES):
            # The planes are the share of each class at a pixel: they add up to the frame or to less, never past it
            # (the background is no plane). One rounding step per plane is allowed.
            broken.append(f'mask planes add up to {int(planes.sum(0).max())} at one pixel')
    quarters = np.bincount((data['lap_fraction'] * 4).astype(int) % 4, minlength=4) / max(rows, 1)
    coverage = {'frames': rows, 'on_road_share': float(data['on_road'].mean()),
                'lap_quarter_shares': np.round(quarters, 3).tolist(),
                'refused_starts': int(data['refused_starts']),
                'rows_with_a_label_not_finite': int((~np.isfinite(data['points']).all((1, 2))).sum()),
                'frames_with_an_attachment': int((data['attachment'] != 'NOTHING').sum())}
    return broken, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--kind', required=True, help='A kind of frames of configs/contract/dataset.json')
    parser.add_argument('--root', type=Path, help="The folder of the contract's logs; default: the dataset's root")
    parser.add_argument('--tracks', nargs='+', help="These tracks instead of the kind's splits, e.g. a quick check's")
    parser.add_argument('--width', type=int, help='The frame width of a reference collection at another size')
    parser.add_argument('--height', type=int, help='Its frame height')
    parser.add_argument('--output', type=Path, required=True, help='The report, as JSON')
    parser.add_argument('--without-masks', action='store_true',
                        help='Logs of release v1, collected before the kinds held masks: do not ask for them')
    args = parser.parse_args()
    dataset = load('dataset')
    kind = dataset['kinds'][args.kind]
    if args.without_masks:
        kind = {**kind, 'seg': False}
    frame = {'width': args.width or dataset['frame']['width'], 'height': args.height or dataset['frame']['height']}
    names = args.tracks or [track for split in kind['splits'] for track in tracks(split)]
    report = {'kind': args.kind, 'tracks': len(names), 'missing': [], 'broken': {}, 'coverage': {}}
    for track in names:
        path = log_path(args.kind, track, args.root)
        if not path.exists():
            report['missing'].append(track)
            continue
        broken, coverage = check_log(np.load(path), kind, frame)
        if broken:
            report['broken'][track] = broken
        report['coverage'][track] = coverage
    report['passed'] = not report['missing'] and not report['broken']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + '\n')
    print(f"{args.kind}: {len(names) - len(report['missing'])} of {len(names)} logs, {len(report['broken'])} break "
          f"a rule; {'passed' if report['passed'] else 'FAILED'} ({args.output})", flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
