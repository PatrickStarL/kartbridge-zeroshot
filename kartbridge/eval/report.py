"""The contract's report of closed-loop evaluations: completed starts, completion rate and mean progress, each with a
95% interval from redrawing the tracks, and the paired difference of every run from a base run.

The 20 starts of one track are close to one trial (their outcomes agree far more often than independent trials
would), so the interval redraws whole tracks with replacement, not starts: a percentile bootstrap over tracks with
the draws, level and seed of configs/contract/evaluation.json. Two runs are compared on the same draws of tracks.
Each run is a folder of per-track reports of kartbridge.eval.unseen; a run that lacks a track of the split is an error.

uv run python -m kartbridge.eval.report --runs baseline=runs/eval/baseline pixel_rl=runs/eval/pixel_rl --base baseline
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..contract import load, tracks


def outcomes(folder, names):
    """Per track, the policy's starts: a (tracks, starts) array of 1 for a completed lap and the highest progress."""
    missing = [name for name in names if not (Path(folder) / f'{name}.json').exists()]
    if missing:
        raise FileNotFoundError(f'{folder} has no report for {missing}')
    completed, progress = [], []
    for name in names:
        report = json.loads((Path(folder) / f'{name}.json').read_text())
        episodes = [episode for episode in report['episodes'] if episode.get('control', 'policy') == 'policy']
        completed.append([float(episode['completed']) for episode in episodes])
        progress.append([episode['highest_progress'] for episode in episodes])
    return np.array(completed), np.array(progress)


def track_draws(tracks_count, interval):
    """Which tracks each redraw takes: (draws, tracks) indices, drawn with replacement."""
    rng = np.random.default_rng(interval['seed'])
    return rng.integers(0, tracks_count, (interval['draws'], tracks_count))


def interval_of(values, level):
    """The central `level` share of a measure's values over the redraws."""
    tail = (1 - level) / 2 * 100
    return [float(np.percentile(values, tail)), float(np.percentile(values, 100 - tail))]


def measures(completed, progress, draws, level):
    """The three measures of one run, each with its interval over the redraws of tracks."""
    starts = completed.size
    redrawn_rate = completed[draws].mean(axis=(1, 2))
    redrawn_progress = progress[draws].mean(axis=(1, 2))
    return {
        'starts': starts,
        'completed': int(completed.sum()),
        'completed_interval': [round(bound * starts, 1) for bound in interval_of(redrawn_rate, level)],
        'completion_rate': float(completed.mean()),
        'completion_rate_interval': interval_of(redrawn_rate, level),
        'mean_progress': float(progress.mean()),
        'mean_progress_interval': interval_of(redrawn_progress, level),
    }


def difference(run, base, draws, level):
    """A run minus a base run on the same tracks, with intervals from the same redraws for both."""
    (completed, progress), (base_completed, base_progress) = run, base
    rate_gap = completed[draws].mean(axis=(1, 2)) - base_completed[draws].mean(axis=(1, 2))
    progress_gap = progress[draws].mean(axis=(1, 2)) - base_progress[draws].mean(axis=(1, 2))
    return {
        'completed': int(completed.sum() - base_completed.sum()),
        'completed_interval': [round(bound * completed.size, 1) for bound in interval_of(rate_gap, level)],
        'completion_rate': float(completed.mean() - base_completed.mean()),
        'completion_rate_interval': interval_of(rate_gap, level),
        'mean_progress': float(progress.mean() - base_progress.mean()),
        'mean_progress_interval': interval_of(progress_gap, level),
    }


def build(folders, base=None, split='unseen'):
    """The report of runs given as {name: folder}: measures per run and per track, and differences from `base`."""
    names = tracks(split)
    return report_of({name: outcomes(folder, names) for name, folder in folders.items()}, base, split)


def report_of(runs, base=None, split='unseen'):
    """The report of runs given as {name: (completed, progress)}, arrays of (tracks, starts) in the split's order."""
    interval = load('evaluation')['stk']['interval']
    names = tracks(split)
    draws = track_draws(len(names), interval)
    report = {'split': split, 'tracks': len(names), 'interval': interval, 'runs': {}, 'per_track': {}}
    for name, (completed, progress) in runs.items():
        report['runs'][name] = measures(completed, progress, draws, interval['level'])
        report['per_track'][name] = {track: {'completed': int(completed[row].sum()),
                                             'mean_progress': float(progress[row].mean())}
                                     for row, track in enumerate(names)}
    if base:
        report['base'] = base
        report['differences'] = {name: difference(run, runs[base], draws, interval['level'])
                                 for name, run in runs.items() if name != base}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runs', nargs='+', required=True, help='name=folder, one per run')
    parser.add_argument('--base', help='The name of the run the others are compared with')
    parser.add_argument('--split', default='unseen')
    parser.add_argument('--output', type=Path, help='Also write the report here as JSON')
    args = parser.parse_args()
    report = build(dict(entry.split('=', 1) for entry in args.runs), args.base, args.split)
    for name, scores in report['runs'].items():
        low, high = scores['completed_interval']
        progress_low, progress_high = scores['mean_progress_interval']
        print(f"{name:24s} completed {scores['completed']}/{scores['starts']} [{low:.0f}, {high:.0f}]  "
              f"mean progress {scores['mean_progress']:.3f} [{progress_low:.3f}, {progress_high:.3f}]")
    for name, gap in report.get('differences', {}).items():
        low, high = gap['completed_interval']
        print(f"{name} - {args.base}: completed {gap['completed']:+d} [{low:+.0f}, {high:+.0f}], "
              f"mean progress {gap['mean_progress']:+.3f} "
              f"[{gap['mean_progress_interval'][0]:+.3f}, {gap['mean_progress_interval'][1]:+.3f}]")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
