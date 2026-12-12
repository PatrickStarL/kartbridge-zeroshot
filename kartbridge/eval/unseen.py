"""Score one method on every track of a split, one process per track: the contract's closed-loop score.

`policy` runs kartbridge.eval.evaluate on a checkpoint, `pipeline` runs kartbridge.eval.pipeline; the arguments after
`--` go to that module. The split's panel, the off-road limit and the game data come from
configs/contract/evaluation.json. A track whose report exists is skipped, so a stopped run is started again with
the same command; a track that fails in this run (add-on tracks can crash the simulator) is listed in failed.txt.

uv run python -m kartbridge.eval.unseen pipeline --output runs/eval/baseline -- \
    --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt --road-model checkpoints/road_rgb253_combined_seed83{1,2,3,4}.pt \
    --mirror --odometry checkpoints/odometry_pose253_seed831.pt
uv run python -m kartbridge.eval.unseen policy --output runs/eval/pixel_rl -- --checkpoint checkpoints/btr_rgb_clean253_seed831_3000k.pt
"""
import argparse
from pathlib import Path
import subprocess
import sys

from ..contract import ROOT, load, tracks

MODULES = {'policy': 'kartbridge.eval.evaluate', 'pipeline': 'kartbridge.eval.pipeline'}


def split_arguments(argv):
    """The runner's own arguments, and those after `--` that go to the method module."""
    if '--' not in argv:
        return argv, []
    cut = argv.index('--')
    return argv[:cut], argv[cut + 1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     usage='%(prog)s {pipeline,policy} [options] -- <arguments of the method module>')
    parser.add_argument('method', choices=sorted(MODULES))
    parser.add_argument('--split', default='unseen', help="'unseen' (the 30 tracks), or 'test' once a method is frozen")
    parser.add_argument('--offroad-seconds', choices=['main', 'beside'], default='main',
                        help="The contract's main off-road rule (leaving the road does not end a start) or the one "
                             'reported beside it')
    parser.add_argument('--output', type=Path, required=True, help='A folder: one report and one log per track')
    own, passed = split_arguments(sys.argv[1:])
    args = parser.parse_args(own)
    stk = load('evaluation')['stk']
    if args.method == 'policy' and '--controls' not in passed:
        passed += ['--controls', 'policy']
    panel = stk['final_test']['panel'] if args.split == stk['final_test']['tracks'] else stk['panel']
    limit = stk['offroad_seconds'][args.offroad_seconds]
    args.output.mkdir(parents=True, exist_ok=True)
    # failed.txt names the tracks this run could not score; a track scored since then has its report.
    (args.output / 'failed.txt').unlink(missing_ok=True)
    for track in tracks(args.split):
        report = args.output / f'{track}.json'
        if report.exists():
            continue
        command = [sys.executable, '-m', MODULES[args.method], *passed, '--track', track, '--panel', panel,
                   '--offroad-seconds', 'none' if limit is None else str(limit),
                   '--asset-root', str(ROOT / stk['asset_root']), '--output', str(report)]
        with (args.output / f'{track}.log').open('w') as log:
            finished = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        if finished.returncode != 0:
            with (args.output / 'failed.txt').open('a') as failed:
                failed.write(f'{track}\n')
        print(f'{track}: {"done" if finished.returncode == 0 else "failed"}', flush=True)


if __name__ == '__main__':
    main()
