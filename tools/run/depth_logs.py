#!/usr/bin/env python3
"""Depth Anything V2 Small's depth of every frame a depth recipe trains and is scored on, computed once.

For each log of the recipe (its kinds on their splits, and the rule's logs of its heldout tracks), writes a log of the
same name under --output (the recipe's depth_root) with the depth as `frame` (n, 1, H, W) uint8, by
kartbridge.models.bridges.DepthFrames.per_frame (the same as the closed loop runs), and the log's labels, uncompressed so
that training reads it in place. A log that exists is skipped, so a stopped run is started again with the same command.

uv run python tools/run/depth_logs.py --recipe configs/road_depth_anything.yaml --output runs/data/contract_depth
"""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kartbridge.contract import log_path, tracks  # noqa: E402
from kartbridge.data.logs import frames_on_disk  # noqa: E402
from kartbridge.models.bridges import DepthFrames, depth_of_frames  # noqa: E402
from kartbridge.models.road_model import training_logs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--root', type=Path, help="The folder of the contract's logs; default: the dataset's root")
    parser.add_argument('--output', type=Path, help="Default: the recipe's depth_root")
    parser.add_argument('--tracks', nargs='+', help='These tracks only, for a quick check')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    recipe = yaml.safe_load(args.recipe.read_text())['road_model']
    output = args.output or Path(recipe['depth_root'])
    logs = dict(training_logs(recipe, args.root, args.tracks))
    logs.update({f'rule/{track}': log_path('rule', track, args.root) for track in args.tracks or tracks(recipe['heldout'])})
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = DepthFrames().to(device).eval()
    began, done, frames_done = time.time(), 0, 0
    for name, path in logs.items():
        target = output / name
        target = target.with_suffix('.npz')
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        data = np.load(path)
        depth = depth_of_frames(model, frames_on_disk(path), device, args.batch_size)
        temporary = target.with_name(target.stem + '.tmp.npz')
        with open(temporary, 'wb') as file:
            np.savez(file, frame=depth, points=data['points'], on_road=data['on_road'], episode=data['episode'])
            file.flush()
            os.fsync(file.fileno())
        temporary.rename(target)
        done += 1
        frames_done += len(depth)
        if done % 50 == 0:
            rate = frames_done / (time.time() - began)
            print(f'{done}/{len(logs)} logs, {frames_done} frames, {rate:.0f} frames/s', flush=True)
    print(f'{done} logs written, {len(logs) - done} were there; {time.time() - began:.0f} s', flush=True)


if __name__ == '__main__':
    main()
