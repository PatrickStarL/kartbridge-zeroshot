"""Watch one episode of STK's built-in AI or of a frozen BTR policy reading frames, optionally saved as an MP4.

uv run python -m kartbridge.eval.watch --ai --track lighthouse --video runs/studies/ai.mp4
"""
import argparse
import json
from pathlib import Path

import cv2
import torch

from ..env.source import SourceEnv
from ..rl.learner import PolicyOnly
from ..runtime import ROOT, configure, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ai', action='store_true', help='Use STK built-in AI instead of a checkpoint')
    mode.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/btr_rgb_seed831_1100k.pt')
    parser.add_argument('--track', help='Default: lighthouse')
    parser.add_argument('--seed', type=int, default=831)
    parser.add_argument('--device', default='auto', help='auto, cpu or cuda:0')
    parser.add_argument('--steps', type=int, help='Stop after this many decisions')
    parser.add_argument('--video', type=Path)
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error('--steps must be positive')
    torch.set_num_threads(2)
    policy = None
    if args.ai:
        config = load_config(device=args.device)
    else:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        config = configure(state['config'], args.device)
        policy = PolicyOnly(config, state['online'])
    env = SourceEnv(config['source'])
    video = None
    steps = 0
    try:
        observation, info = env.reset(seed=args.seed, options={
            'track': args.track or config['source']['track'], 'controller': 'ai' if args.ai else 'player'})
        if args.video:
            args.video.parent.mkdir(parents=True, exist_ok=True)
            source = config['source']
            video = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*'mp4v'),
                                    1 / source['step_size'], (source['render_width'], source['render_height']))
            if not video.isOpened():
                raise RuntimeError(f'Cannot write video: {args.video}')
        while not env.done and (args.steps is None or steps < args.steps):
            action = policy.action(observation) if policy is not None else 2
            observation, _, _, _, info = env.step(action)
            steps += 1
            if video is not None:
                video.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
        print(json.dumps({'controller': 'ai' if args.ai else 'policy', 'track': info['track'],
                          'steps': steps, 'highest_progress': info['highest_progress'],
                          'completed': info['end_reason'] == 'completed',
                          'end_reason': info['end_reason'] or 'step_limit'}), flush=True)
    finally:
        if video is not None:
            video.release()
        env.close()


if __name__ == '__main__':
    main()
