#!/usr/bin/env python3
"""The route of a Mario Kart Wii track from the CPU karts' paths, and the road ahead on it: the oracle's input.

STK's road is the centerline at 5, 10, 12.5, 20 and 30 m ahead in the kart's frame (kartbridge.env.geometry). Mario
Kart Wii has no centerline we can read, but its CPU karts drive every track: the route is their mean path over a lap,
by race completion, from the traces of VS races (tools/mkw/drive.py --race --follow --trace; chain.sh stage vs).
Our kart's race completion places it on the route; its position and rotation turn the route ahead into its frame.
The route is privileged, read from memory: it drives the oracle, a diagnostic upper bound for control, never a
zero-shot result (docs/MARIO_KART.md section 5).

A game unit is SCALE metres and the kart's right is SIGN: fitted on the exploration branch, where the road models'
own readings were closest to the route over the 32 tracks (record 4.35; docs/MARIO_KART.md section 6.2).

uv run python tools/mkw/route.py build --traces $MKW_ROOT/traces/vs_final --output $MKW_ROOT/routes
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import warnings

import numpy as np

from kartbridge.env.geometry import LOOKAHEADS

LAP_POINTS = 2000
SCALE = 0.0025
SIGN = -1.


def build_route(traces):
    """The CPU karts' mean path over a lap: world xyz at LAP_POINTS lap fractions, and the arc length in the xz plane."""
    grid = (np.arange(LAP_POINTS) + 0.5) / LAP_POINTS
    curves = []
    for trace in traces:
        # Kart 0 is ours; the others are the CPU karts.
        completion, position = trace['completion'][:, 1:], trace['position'][:, 1:]
        for kart in range(completion.shape[1]):
            for lap in range(1, 4):
                inside = (completion[:, kart] >= lap) & (completion[:, kart] < lap + 1)
                if inside.sum() < 50:
                    continue
                u, p = completion[inside, kart] - lap, position[inside, kart]
                order = np.argsort(u)
                u, p = u[order], p[order]
                covered = (grid >= u[0]) & (grid <= u[-1])
                curve = np.full((LAP_POINTS, 3), np.nan)
                curve[covered] = np.stack([np.interp(grid[covered], u, p[:, axis]) for axis in range(3)], axis=1)
                curves.append(curve)
    if not curves:
        raise ValueError('no CPU kart covers a lap in these traces')
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)    # a fraction no CPU kart covered: filled in below
        route = np.nanmean(np.stack(curves), axis=0)
    known = np.isfinite(route[:, 0])
    for axis in range(3):    # a fraction no CPU kart passed (rare): interpolated round the lap
        route[~known, axis] = np.interp(grid[~known], grid[known], route[known, axis], period=1.)
    steps = np.linalg.norm(np.diff(np.vstack([route, route[:1]])[:, [0, 2]], axis=0), axis=1)
    return {'grid': grid, 'route': route, 'arc': np.concatenate([[0.], np.cumsum(steps)[:-1]]),
            'length': float(steps.sum()), 'curves': len(curves)}


def load_route(path):
    data = np.load(path)
    return {key: data[key] for key in data.files}


def heading(rotation):
    """The kart's forward direction in the xz plane: its +z axis turned by the quaternion (x, y, z, w)."""
    x, y, z, w = np.asarray(rotation, dtype=np.float64).T
    forward = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)
    flat = forward[..., [0, 2]]
    return flat / np.linalg.norm(flat, axis=-1, keepdims=True)


def road_points(route, state, scale=SCALE, sign=SIGN, lookaheads=LOOKAHEADS):
    """The route at the lookaheads (metres) ahead of our kart along the track, as (lateral, forward) metres rows,
    lateral positive to the kart's right as in STK. state holds position, rotation and race_completion."""
    grid, xyz, arc, length = route['grid'], route['route'], route['arc'], float(route['length'])
    along = np.interp(np.mod(state['race_completion'], 1.), grid, arc, period=1.)
    targets = np.mod(along + np.asarray(lookaheads) / scale, length)
    closed_arc = np.append(arc, length)
    world = np.stack([np.interp(targets, closed_arc, np.append(xyz[:, axis], xyz[0, axis])) for axis in (0, 2)], axis=-1)
    offsets = world - np.asarray(state['position'])[[0, 2]]
    forward_axis = heading(np.asarray(state['rotation'])[None])[0]
    lateral = sign * (offsets[:, 0] * forward_axis[1] - offsets[:, 1] * forward_axis[0])
    forward = offsets @ forward_axis
    return (np.stack([lateral, forward], axis=-1) * scale).astype(np.float32)


def build(args):
    """One route per track from the traced VS races in --traces (<track>_<perturbation>.npz)."""
    by_track = defaultdict(list)
    for path in sorted(args.traces.glob('*.npz')):
        by_track[path.stem.rsplit('_', 1)[0]].append(dict(np.load(path)))
    args.output.mkdir(parents=True, exist_ok=True)
    built = {}
    for track, traces in by_track.items():
        route = build_route(traces)
        np.savez_compressed(args.output / f'{track}.npz', **route)
        built[track] = {'curves': route['curves'], 'length_units': round(route['length'], 1)}
    print(json.dumps(built))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('build')
    command.add_argument('--traces', type=Path, required=True, help='A folder of drive.py --trace files')
    command.add_argument('--output', type=Path, required=True, help='A folder: one <track>.npz each')
    args = parser.parse_args()
    {'build': build}[args.command](args)


if __name__ == '__main__':
    main()
