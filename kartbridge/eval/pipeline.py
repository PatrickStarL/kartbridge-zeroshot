"""Score the pipeline (road models read the road from the frames, the teacher steers on it) on one track's 20 starts.

The starts, the scoring and the report are those of kartbridge.eval.evaluate. The teacher's speed is what the odometry
reads from the same frames (--odometry), or a constant (--speed); the pipeline never reads the simulator's state.
With --edit every frame is changed before the models read it, as kartbridge.eval.standins does offline: another game's
camera, HUD or vehicle as a stand-in, in closed loop.

uv run python -m kartbridge.eval.pipeline --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt \
    --road-model checkpoints/road_rgb253_combined_seed83{1,2,3,4}.pt --mirror \
    --odometry checkpoints/odometry_pose253_seed831.pt --track snowtuxpeak --output runs/eval/pipeline/snowtuxpeak.json
"""
import argparse
import json
from pathlib import Path

import torch

from ..env.source import SourceEnv
from ..pipeline.reader import Pipeline
from .evaluate import evaluation_source, panel_conditions, run_episode, summarize
from .standins import EDITS


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--road-model', type=Path, nargs='+', required=True,
                        help='Road models, or students whose road head is read; the teacher reads the mean of their roads')
    parser.add_argument('--mirror', action='store_true', help='Read each frame and its mirror image, and average the two roads')
    speed = parser.add_mutually_exclusive_group(required=True)
    speed.add_argument('--odometry', type=Path, help='Give the teacher the speed this odometry reads from the frames')
    speed.add_argument('--speed', type=float, help='Give the teacher this constant speed, m/s')
    parser.add_argument('--track', required=True)
    parser.add_argument('--panel', choices=['validation', 'test'], default='validation',
                        help="'test' is for the final test tracks, run once per method after it is frozen")
    parser.add_argument('--offroad-seconds', default='none', help='Seconds off the road that end an episode, or "none"')
    parser.add_argument('--asset-root', type=Path, help='Game data folder, for add-on tracks; default: the built-in one')
    parser.add_argument('--edit', choices=sorted(EDITS), help="Change every frame as kartbridge.eval.standins does")
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pipeline = Pipeline(args.road_model, args.teacher, args.mirror, args.odometry, args.speed)
    # The environment and the evaluation take the road models' config; they differ only in the network.
    source = evaluation_source(pipeline.config['source'], args.offroad_seconds, args.asset_root)

    def act(observation, info):
        if args.edit:
            # As standins.read_track: the edit works on a batch of stacks and gives fractions of a level.
            edited = EDITS[args.edit](torch.as_tensor(observation[None]))
            observation = edited.round().clamp(0, 255).to(torch.uint8)[0].numpy()
        return pipeline.action(observation)

    env = SourceEnv(source)
    try:
        episodes = [{'control': 'policy', **run_episode(env, source, args.track, condition, act)}
                    for condition in panel_conditions(args.panel)]
    finally:
        env.close()
    report = {'teacher': args.teacher.name, 'road_model': [path.name for path in args.road_model],
              'mirror': args.mirror, 'edit': args.edit, 'track': args.track, 'panel': args.panel,
              'offroad_seconds': source['offroad_seconds'],
              'speed': f'odometry {args.odometry.name}' if args.odometry else args.speed,
              'summary': {'policy': summarize(episodes, 'policy')}, 'episodes': episodes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
