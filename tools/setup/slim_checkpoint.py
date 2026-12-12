#!/usr/bin/env python3
"""Write a road model's checkpoint without the frozen DINOv2 weights, so that it is small enough to track.

A road model with the frozen DINOv2 ViT-S/14 stores the encoder's 84 MB with its own 2 MB. The encoder is never
trained and torch.hub downloads the same weights when the network is built, so the copy here leaves them out;
kartbridge.models.road_model.load_weights accepts both kinds. The output reads exactly as the input does (checked here on
random frames before it is written).

uv run python tools/setup/slim_checkpoint.py runs/road_models/contract/seed831.pt \
    --output checkpoints/road_contract_seed831.pt
"""
import argparse
from pathlib import Path

import torch

from kartbridge.models.road_model import FROZEN_ENCODER, RoadNet, load_weights
from kartbridge.runtime import configure


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    slim = {**saved, 'road_model': {key: value for key, value in saved['road_model'].items()
                                    if not key.startswith(FROZEN_ENCODER)}}
    if len(slim['road_model']) == len(saved['road_model']):
        raise SystemExit(f'{args.checkpoint} has no frozen DINOv2 weights to leave out')
    config = configure(saved['config'], 'cpu')
    source = config['source']
    frames = torch.rand(2, 3 * source['history'], source['height'], source['width'])
    readings = []
    for weights in (saved['road_model'], slim['road_model']):
        network = RoadNet(config, frames.shape[1])
        load_weights(network, weights)
        network.eval()
        with torch.inference_mode():
            readings.append(network(frames))
    if not torch.equal(*readings):
        raise SystemExit('the slim checkpoint reads differently; not written')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, args.output)
    print(f'{args.output}: {args.output.stat().st_size / 1e6:.1f} MB, reads as {args.checkpoint} does', flush=True)


if __name__ == '__main__':
    main()
