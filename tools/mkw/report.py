#!/usr/bin/env python3
"""Read the Mario Kart Wii reports of tools/mkw/drive.py: the methods' scores, a table per track, two reports compared.

summary   the standard report of one or more methods, the one experiments/mario_kart_wii/ quotes: on the 32
          tracks and on the game's easier and harder 16, the starts that finish a lap and the mean progress, each
          with a 95% interval from redrawing the tracks; how the other starts ended; the race's four measures when
          the method has a race report; and every method minus --base (and its multiple of --base's finished starts)
          on the same draws. A method named alone is found by chain.sh's file names in --reports (tracks_<name>.json
          and tracks_more_<name>.json, race_rescue_<name>.json); name=path[,path...] gives the files. A method that
          lacks one of the 32 tracks, or a track with another number of starts, is an error unless --allow-partial.

table     every report in a folder, one row per track: starts that finish a lap, mean progress, and how the failed
          starts ended (END_KINDS, a reading aid, not a score).
compare   one report (or a folder of per-track reports) against a base on the tracks both drove, as the contract
          compares STK runs (kartbridge.eval.report): the difference in starts that finish a lap and in mean progress,
          with 95% intervals from redrawing the tracks (configs/contract/evaluation.json, mkw.interval). A track's five
          starts are close to one trial, so the tracks are what is redrawn. --group takes the game's easier or harder
          16 tracks only.
race      the main score (docs/mario_kart_wii.md section 5): one three-lap time trial per track under the game's rules.
          Four measures: tracks finished, the mean share of the race covered, rescues per race (finished tracks
          split into those without and with a rescue), and on finished tracks the time over the CPU karts' median
          time on that track (--vs, a report of VS races).

uv run python tools/mkw/report.py summary --runs final btr253 btr3 minimap_graph straight oracle --base final \
    --output runs/eval/mkw/summary.json
uv run python tools/mkw/report.py table --reports runs/eval/mkw
uv run python tools/mkw/report.py compare --other runs/eval/mkw/tracks{,_more}_btr253.json --base runs/eval/mkw/tracks{,_more}_final.json
uv run python tools/mkw/report.py race --report runs/eval/mkw/race_rescue_varied.json --vs runs/eval/mkw/vs_varied.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from kartbridge.contract import load as load_contract
from kartbridge.eval.report import difference, measures as interval_measures, track_draws

# How a failed start ended, read from its last decisions (rows of race completion, speed, position, rotation, level).
# The thresholds were set on the 43 failed starts of tracks_speed14_varied and checked by eye on one film per track
# (13 tracks, 2026-11-23): fell and stuck matched the films; a start that ends turned round near a wall can read as
# adrift. A reading aid, not a score.
END_KINDS = {
    'fell': 'left the track and was put back by the game: its position jumps',
    'wrong_way': 'its race completion went down: the kart is turned round (on film the game shows its U-turn sign)',
    'stuck': 'stands against something',
    'adrift': 'moves without getting on: slowly off the road, in a loop, or along a wall',
    'unknown': 'the report has no last decisions (made before 2026-11-23 evening)',
}
CRUISE = 70.     # units a frame at full speed on the road
RESCUE_JUMP = 5000.    # units in one decision: the game carrying the kart back (13,000 to 25,000 seen; driving is 440)


def end_kind(episode):
    tail = np.array(episode.get('tail') or [], dtype=np.float64)
    if len(tail) < 20:
        return 'unknown'
    completion, speed, position = tail[:, 0], tail[:, 1], tail[:, 2:5]
    step = np.linalg.norm(np.diff(position, axis=0), axis=1)
    if (step > RESCUE_JUMP).any():
        return 'fell'
    last = slice(-30, None)
    if np.median(np.abs(speed[last])) < 0.15 * CRUISE:
        return 'stuck'
    if completion[-1] < completion.max() - 0.004:
        return 'wrong_way'
    return 'adrift'


def load(path):
    path = Path(path)
    files = sorted(p for p in path.glob('*.json') if not p.stem.endswith('_lap')) if path.is_dir() else [path]
    return [e for f in files if f.exists() for e in json.loads(f.read_text())['episodes']]


def table(args):
    reports = {p.stem: json.loads(p.read_text()) for p in sorted(args.reports.glob('*.json'))
               if 'episodes' in p.read_text()[:20000]}
    reports = {name: r['episodes'] for name, r in reports.items() if r['episodes'] and not r.get('race')}
    tracks = sorted({e['savestate'] for es in reports.values() for e in es})
    names = [n for n in reports if not args.only or any(word in n for word in args.only)]
    print('track'.ljust(26) + ''.join(n[:20].rjust(22) for n in names))
    for track in tracks:
        cells = []
        for name in names:
            es = [e for e in reports[name] if e['savestate'] == track]
            if not es:
                cells.append('')
                continue
            kinds = Counter(end_kind(e) for e in es if not e['completed'])
            ends = ' '.join(f'{k[:2]}{n}' for k, n in kinds.items() if k != 'unknown')
            cells.append(f"{sum(e['completed'] for e in es)}/{len(es)} {100 * np.mean([e['highest_progress'] for e in es]):3.0f}% {ends}")
        print(track.removesuffix('.sav').ljust(26) + ''.join(c.rjust(22) for c in cells))
    print('all'.ljust(26) + ''.join(
        f"{100 * np.mean([e['completed'] for e in reports[n]]):.0f}% {100 * np.mean([e['highest_progress'] for e in reports[n]]):.0f}% ({len(reports[n])})".rjust(22)
        for n in names))


def outcomes(episodes, units):
    """Per track of `units`, its starts in perturbation order: (tracks, starts) arrays of completed laps and progress."""
    completed, progress = [], []
    for unit in units:
        starts = sorted((e for e in episodes if e['savestate'] == unit), key=lambda e: e['perturb_action'])
        completed.append([float(e['completed']) for e in starts])
        progress.append([min(e['highest_progress'], 1.) for e in starts])
    return np.array(completed), np.array(progress)


def compare(args):
    other = [e for path in args.other for e in load(path)]
    base = [e for path in args.base for e in load(path)]
    units = sorted({e['savestate'] for e in other} & {e['savestate'] for e in base})
    if args.tracks:
        units = [unit for unit in units if unit.removesuffix('.sav') in args.tracks]
    if args.group:
        group = load_contract('evaluation')['mkw']['groups'][args.group]
        units = [unit for unit in units if unit.removesuffix('.sav') in group]
    if not units:
        print('no track in both reports')
        return
    interval = load_contract('evaluation')['mkw']['interval']
    draws = track_draws(len(units), interval)
    other_run, base_run = outcomes(other, units), outcomes(base, units)
    if other_run[0].shape != base_run[0].shape:
        raise SystemExit('the two reports do not have the same starts on every track')
    gap = difference(other_run, base_run, draws, interval['level'])
    for name, run in (('other', other_run), ('base', base_run)):
        scores = interval_measures(*run, draws, interval['level'])
        print(f"{name}: {scores['completed']} of {scores['starts']} starts finish a lap "
              f"[{scores['completed_interval'][0]:.0f}, {scores['completed_interval'][1]:.0f}], mean progress "
              f"{100 * scores['mean_progress']:.0f}% [{100 * scores['mean_progress_interval'][0]:.0f}, "
              f"{100 * scores['mean_progress_interval'][1]:.0f}]")
    print(f"other - base on {len(units)} tracks: {gap['completed']:+d} starts "
          f"[{gap['completed_interval'][0]:+.0f}, {gap['completed_interval'][1]:+.0f}], mean progress "
          f"{100 * gap['mean_progress']:+.0f} points [{100 * gap['mean_progress_interval'][0]:+.0f}, "
          f"{100 * gap['mean_progress_interval'][1]:+.0f}]")


def cpu_times(paths):
    """Per savestate, the CPU karts' median three-lap time in VS races; of several reports, the one where more karts
    finished."""
    cpu, counted = {}, {}
    for e in [e for path in paths or [] for e in load(path)]:
        times = [laps[-1] for laps in e.get('cpu_lap_times', []) if laps and laps[-1] is not None]
        if times and len(times) > counted.get(e['savestate'], 0):
            cpu[e['savestate']], counted[e['savestate']] = float(np.median(times)), len(times)
    return cpu


def race_measures(episodes, cpu):
    """The race's four measures (docs/mario_kart_wii.md section 5) from one race per track."""
    finished = [e for e in episodes if e['finished_race']]
    ratios = [e['seconds'] / cpu[e['savestate']] for e in finished if e['savestate'] in cpu]
    return {'tracks': len(episodes), 'finished': len(finished),
            'finished_without_rescue': sum(not e.get('rescues') for e in finished),
            'mean_share_of_race': float(np.mean([e['race_progress'] for e in episodes])),
            'rescues_per_race': float(np.mean([len(e.get('rescues', [])) for e in episodes])),
            'time_over_cpu_median': float(np.median(ratios)) if ratios else None, 'timed_tracks': len(ratios)}


def method_files(spec, folder, race_folder):
    """name, its comparison reports and its race report (or None), from 'name' or 'name=path[,path...]'."""
    name, _, paths = spec.partition('=')
    if paths:
        files = [file for path in map(Path, paths.split(','))
                 for file in (sorted(path.glob('*.json')) if path.is_dir() else [path])]
    else:
        files = [folder / f'tracks_{name}.json', folder / f'tracks_more_{name}.json']
        if name == 'oracle' and not files[0].exists():
            files = [folder / 'oracle.json']
        files = [path for path in files if path.exists()]
    if not files:
        raise SystemExit(f'{name}: no report found in {folder}; give name=path[,path...]')
    race_file = race_folder / f'race_rescue_{name}.json'
    return name, files, race_file if race_file.exists() else None


def summary(args):
    groups = load_contract('evaluation')['mkw']['groups']
    interval = load_contract('evaluation')['mkw']['interval']
    every = sorted(f'{track}.sav' for track in groups['easier'] + groups['harder'])
    cpu = cpu_times(args.vs if args.vs is not None else sorted((args.races or args.reports).glob('vs_*.json')))
    runs, report = {}, {'game': 'Mario Kart Wii', 'protocol': 'one lap from the grid, 5 starts per track',
                        'interval': interval, 'methods': {}}
    for spec in args.runs:
        name, files, race_file = method_files(spec, args.reports, args.races or args.reports)
        episodes = [e for path in files for e in load(path)]
        heads = [json.loads(path.read_text()) for path in files]
        kinds = {'diagnostic' if head.get('controller') == 'oracle' else head.get('kind_of_result', 'zero-shot')
                 for head in heads}
        units = [unit for unit in every if any(e['savestate'] == unit for e in episodes)]
        starts = Counter(e['savestate'] for e in episodes)
        if (len(units) < len(every) or len(set(starts.values())) > 1) and not args.allow_partial:
            missing = sorted(unit.removesuffix('.sav') for unit in set(every) - set(units))
            raise SystemExit(f'{name}: {len(units)} of {len(every)} tracks (missing {missing}), starts per track '
                             f'{sorted(set(starts.values()))}; run the missing tracks or pass --allow-partial')
        runs[name] = (units, outcomes(episodes, units))
        scores = {'kind_of_result': '/'.join(sorted(kinds)), 'files': [str(path) for path in files],
                  'tracks': len(units)}
        for group, members in (('all', None), ('easier', groups['easier']), ('harder', groups['harder'])):
            chosen = [i for i, unit in enumerate(units) if members is None or unit.removesuffix('.sav') in members]
            if not chosen:    # a partial run without a track of this group
                scores[group] = None
                continue
            completed, progress = (array[chosen] for array in runs[name][1])
            scores[group] = interval_measures(completed, progress, track_draws(len(chosen), interval), interval['level'])
        scores['ends'] = dict(Counter('finished' if e['completed'] else end_kind(e) for e in episodes
                                      if e['savestate'] in units))
        if race_file:
            race_episodes = [e for e in load(race_file) if 'race_progress' in e]
            scores['race'] = {'file': str(race_file), **race_measures(race_episodes, cpu)}
        report['methods'][name] = scores
    if args.base:
        report['base'] = args.base
        report['differences'] = {}
        base_units, (base_completed, base_progress) = runs[args.base]
        for name, (units, (completed, progress)) in runs.items():
            if name == args.base:
                continue
            shared = [unit for unit in units if unit in base_units]
            mine = [units.index(unit) for unit in shared]
            theirs = [base_units.index(unit) for unit in shared]
            draws = track_draws(len(shared), interval)
            other_run, base_run = (completed[mine], progress[mine]), (base_completed[theirs], base_progress[theirs])
            gap = difference(other_run, base_run, draws, interval['level'])
            gap['tracks'] = len(shared)
            gap['completed_multiple_of_base'] = (float(base_run[0].sum() / other_run[0].sum())
                                                 if other_run[0].sum() else None)
            report['differences'][name] = gap
    print(f"Mario Kart Wii, {len(every)} tracks x 5 starts, one lap from the grid; [95% interval, tracks redrawn]")
    print(f"{'method':16s}{'kind':11s}{'finish a lap':>20s}{'mean progress':>18s}{'easier 16':>14s}{'harder 16':>14s}"
          f"  ends of the other starts")
    for name, scores in report['methods'].items():
        everything = scores['all']
        low, high = everything['completed_interval']
        plow, phigh = everything['mean_progress_interval']
        ends = ' '.join(f"{'not recorded' if kind == 'unknown' else kind.replace('_', ' ')} {count}"
                        for kind, count in sorted(scores['ends'].items()) if kind != 'finished')
        print(f"{name:16s}{scores['kind_of_result']:11s}"
              f"{everything['completed']:>6d}/{everything['starts']} [{low:.0f}, {high:.0f}]".ljust(47)
              + f"{100 * everything['mean_progress']:>5.0f}% [{100 * plow:.0f}, {100 * phigh:.0f}]".ljust(18)
              + ''.join((f"{scores[g]['completed']}/{scores[g]['starts']} {100 * scores[g]['mean_progress']:.0f}%"
                         if scores[g] else '-').rjust(14) for g in ('easier', 'harder'))
              + f"  {ends}")
    for name, scores in report['methods'].items():
        if 'race' in scores:
            race_scores = scores['race']
            timed = (f"; {race_scores['time_over_cpu_median']:.2f}x the CPU karts' median time on "
                     f"{race_scores['timed_tracks']} finished tracks" if race_scores['time_over_cpu_median'] else '')
            print(f"{name} race, three laps under the game's rules: {race_scores['finished']} of {race_scores['tracks']} "
                  f"finished ({race_scores['finished_without_rescue']} without a rescue); "
                  f"{100 * race_scores['mean_share_of_race']:.0f}% of the race on average; "
                  f"{race_scores['rescues_per_race']:.1f} rescues a race{timed}")
    for name, gap in report.get('differences', {}).items():
        low, high = gap['completed_interval']
        multiple = gap['completed_multiple_of_base']
        print(f"{name} - {args.base} on {gap['tracks']} tracks: {gap['completed']:+d} starts [{low:+.0f}, {high:+.0f}], "
              f"mean progress {100 * gap['mean_progress']:+.0f} points [{100 * gap['mean_progress_interval'][0]:+.0f}, "
              f"{100 * gap['mean_progress_interval'][1]:+.0f}]"
              + (f"; {args.base} finishes {multiple:.1f}x as many" if multiple else ''))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1) + '\n')


def race(args):
    episodes = [e for e in load(args.report) if 'race_progress' in e]
    if not episodes:
        print('no race in this report')
        return
    cpu = cpu_times(args.vs)
    finished = [e for e in episodes if e['finished_race']]
    has_rescues = all('rescues' in e for e in episodes)
    clean = [e for e in finished if not e.get('rescues')]
    ratios = [e['seconds'] / cpu[e['savestate']] for e in finished if e['savestate'] in cpu]
    line = (f'{len(finished)} of {len(episodes)} tracks finished'
            + (f' ({len(clean)} without a rescue, {len(finished) - len(clean)} with)' if has_rescues else '')
            + f'; mean share of the race {100 * np.mean([e["race_progress"] for e in episodes]):.0f}%')
    if has_rescues:
        line += f'; {np.mean([len(e["rescues"]) for e in episodes]):.1f} rescues a race'
    if ratios:
        line += f'; on {len(ratios)} finished tracks {np.median(ratios):.2f} times the CPU karts\' median time (median)'
    print(line)
    if args.tracks:
        for e in sorted(episodes, key=lambda e: -e['race_progress']):
            ratio = f"{e['seconds'] / cpu[e['savestate']]:.2f}x" if e['finished_race'] and e['savestate'] in cpu else ''
            print(f"  {e['savestate'].removesuffix('.sav').ljust(24)} {100 * e['race_progress']:4.0f}% "
                  f"{'finished' if e['finished_race'] else e['end_reason']:9s} {len(e.get('rescues', [])):2d} rescues "
                  f"{e['seconds']:6.1f} s {ratio}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('summary')
    command.add_argument('--runs', nargs='+', required=True,
                         help="Methods: a name found by chain.sh's file names in --reports, or name=path[,path...]")
    command.add_argument('--base', help='The method the others are compared with, on the same track draws')
    command.add_argument('--reports', type=Path, default=Path('runs/eval/mkw'))
    command.add_argument('--races', type=Path, help='The folder of race_rescue_<name>.json and vs_*.json; default: --reports')
    command.add_argument('--vs', type=Path, nargs='+',
                         help="Reports of VS races for the CPU karts' times; default: every vs_*.json in --races")
    command.add_argument('--allow-partial', action='store_true', help='Score a method on the tracks it has')
    command.add_argument('--output', type=Path, help='Also write the report here as JSON')
    command = commands.add_parser('table')
    command.add_argument('--reports', type=Path, default=Path('runs/eval/mkw'))
    command.add_argument('--only', nargs='+', help='Reports whose name holds one of these words')
    command = commands.add_parser('compare')
    command.add_argument('--other', type=Path, nargs='+', required=True)
    command.add_argument('--base', type=Path, nargs='+', required=True)
    command.add_argument('--tracks', nargs='+')
    command.add_argument('--group', choices=['easier', 'harder'],
                         help="Only the game's easier or harder 16 tracks (configs/contract/evaluation.json, mkw.groups)")
    command = commands.add_parser('race')
    command.add_argument('--report', type=Path, required=True, help='A report of drive.py --race on the time trials')
    command.add_argument('--vs', type=Path, nargs='+', help="Reports of VS races, for the CPU karts' times")
    command.add_argument('--tracks', action='store_true', help='Also one line per track')
    args = parser.parse_args()
    {'summary': summary, 'table': table, 'compare': compare, 'race': race}[args.command](args)


if __name__ == '__main__':
    main()
