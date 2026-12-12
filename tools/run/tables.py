"""Recompute every table of experiments/ from the saved per-track and per-start results, without the simulator.

Each table is a report of kartbridge.eval.report (SuperTuxKart) or of tools/mkw/report.py summary (Mario Kart Wii)
over result folders under experiments/. The tables are written to experiments/tables.json; --check recomputes them
and fails if the saved file differs. The Markdown files quote them in blocks that open with
`<!-- table <name>: <run> <run> ... -->` and close with `<!-- /table -->`; --docs rewrites those blocks from
experiments/tables.json, and --check also fails when a block differs from what the file gives. Run from the
repository root.

uv run python tools/run/tables.py --check
uv run python tools/run/tables.py --output experiments/tables.json --docs
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from kartbridge.contract import tracks  # noqa: E402
from kartbridge.eval.report import build, outcomes, report_of  # noqa: E402

E = 'experiments'
STK = {
    'main': f'{E}/main_method/results/stk',
    'variants': f'{E}/road_reader_variants/results/stk',
    'ablations': f'{E}/ablations/results/stk',
    'baselines': f'{E}/baselines/results/stk',
    'depth': f'{E}/depth_anything/results/stk',
    'generated': f'{E}/generated_tracks/results/stk',
    'stk15': f'{E}/masks_and_depth_stk15/results/eval',
}
MKW = f'{E}/mario_kart_wii/results'
DEPTH_ROWS = ['depth_anything', 'dinov2_depth_anything']
E1_ROWS = ['e1_dinov2', 'e1_real_and_generated', 'e1_generated_253', 'e1_generated_1000']


def stk_run(name):
    """The folder of a SuperTuxKart run, by its name."""
    for folder in STK.values():
        if (ROOT / folder / name).is_dir():
            return f'{folder}/{name}'
    raise FileNotFoundError(name)


def stk_tables():
    """The SuperTuxKart tables: each a base, its runs and the split."""
    return {
        # The main comparison: every method of the main table against the baseline, four seeds a pipeline.
        'stk_unseen': ('baseline', ['contract', 'teacher_true_road', 'baseline', 'dinov2_three_kinds', 'varied_4_29',
                                    'final_280x150', 'pixel_rl_clean253', 'student_first'], 'unseen'),
        # The same methods against the contract's main method.
        'stk_unseen_vs_contract': ('contract', ['contract', 'baseline', 'dinov2_three_kinds', 'varied_4_29',
                                                'final_280x150', 'pixel_rl_clean253', 'student_first',
                                                'teacher_true_road'], 'unseen'),
        # Two-seed methods against the main method's seeds 831 and 832.
        'stk_unseen_two_seeds': ('contract_2seeds', ['contract_2seeds', 'ablation_kinds', *DEPTH_ROWS, *E1_ROWS],
                                 'unseen'),
        # The 2 s rule, against the main method's four seeds under the same rule.
        'stk_unseen_2s': ('contract_2s', ['contract_2s', *[f'{row}_2s' for row in DEPTH_ROWS + E1_ROWS]], 'unseen'),
        # The rows with generated tracks against DINOv2 trained on the same E1 collection.
        'stk_unseen_e1': ('e1_dinov2', E1_ROWS, 'unseen'),
        # The depth and E1 rows against the final four, a reference with four seeds.
        'stk_unseen_vs_final': ('final_280x150', ['final_280x150', *DEPTH_ROWS, *E1_ROWS], 'unseen'),
        # The earlier snapshot of masks and depth as the reader's input: two-seed readers, and seed 831 alone.
        'stk15_two_seeds': ('dino_831_832', ['dino_831_832', 'rgb_831_832', 'pseg_mix_831_832', 'fusion_831_832',
                                             'dino_pseg_mix_831_832', 'dapseg_mix_831_832', 'fusion_da_831_832',
                                             'reference_4.29_dinov2'], 'unseen'),
        'stk15_vs_masks': ('pseg_mix_831_832', ['pseg_mix_831_832', 'dapseg_mix_831_832'], 'unseen'),
        'stk15_seed831': ('dino_831', ['dino_831', 'rgb_831', 'pseg_mix_831', 'fusion_831', 'dapseg_mix_831',
                                       'fusion_da_831'], 'unseen'),
        # The final test tracks, scored once.
        'stk_test': (None, ['contract_test'], 'test'),
    }


def per_track_tables():
    """Tables whose per-start reports are not kept, from a CSV of per-track totals: each a file, a rule, a base and
    its runs. A track's 20 starts enter as its completed count and its mean progress (to 4 decimals), which gives the
    completed starts and their intervals exactly, and mean progress to within rounding."""
    masks = f'{E}/mask_readers_v2/results/per_track.csv'
    readers = ['scratch', 'mask', 'seg_only', 'dinov2', 'original']
    return {
        'stk_mask_readers': (masks, 'main', 'scratch', readers),
        'stk_mask_readers_2s': (masks, '2s', 'scratch', readers),
        'stk_masks_vs_seg_only': (masks, 'main', 'mask', ['mask', 'seg_only']),
        'stk_masks_vs_seg_only_2s': (masks, '2s', 'mask', ['mask', 'seg_only']),
    }


def mixed_tables():
    """Tables that pair runs kept as per-start reports with runs kept as per-track totals: each a base, the runs with
    reports, and a per-track CSV with its rule and runs."""
    masks = f'{E}/mask_readers_v2/results/per_track.csv'
    return {
        # The main method against the original BTR learner, the BTR row of the top README.
        'stk_contract_vs_btr': ('contract', ['contract'], (masks, 'main', ['original'])),
    }


def csv_outcomes(path, rule, names):
    """{name: (completed, progress)} arrays of (tracks, starts) from a per-track CSV, in the unseen split's order."""
    rows = {(row['name'], row['track']): row for row in csv.DictReader(open(ROOT / path)) if row['rule'] == rule}
    result = {}
    for name in names:
        completed, progress = [], []
        for track in tracks('unseen'):
            row = rows[(name, track)]
            starts, done = int(row['starts']), int(row['completed'])
            completed.append([1.0] * done + [0.0] * (starts - done))
            progress.append([float(row['mean_progress'])] * starts)
        result[name] = (np.array(completed), np.array(progress))
    return result


def mkw_tables():
    """The Mario Kart Wii tables: each a base and its runs as name=folder."""
    comparison = f'{MKW}/comparison'
    main = ['final', 'contract', 'varied', 'oracle', 'btr253', 'btr3', 'minimap_graph', 'straight', 'random']
    rows = [f'{row}={E}/depth_anything/results/mkw/{row}' for row in DEPTH_ROWS]
    rows += [f'{row}={E}/generated_tracks/results/mkw/{row}' for row in E1_ROWS]
    return {
        'mkw': ('final', [f'{name}={comparison}/{name}' for name in main] + rows),
        'mkw_vs_contract': ('contract', [f'{name}={comparison}/{name}' for name in ['contract', *main[:1], *main[2:]]]
                            + rows),
    }


def mkw_summary(base, runs):
    """tools/mkw/report.py summary on these runs, as the JSON it writes."""
    spec = importlib.util.spec_from_file_location('mkw_report', ROOT / 'tools/mkw/report.py')
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / 'summary.json'
        args = argparse.Namespace(runs=runs, base=base, reports=Path(f'{MKW}/comparison'), races=Path(f'{MKW}/race'),
                                  vs=None, allow_partial=False, output=output)
        # Relative paths, so that the saved tables name the result files as the repository does.
        with contextlib.chdir(ROOT), contextlib.redirect_stdout(io.StringIO()):
            report.summary(args)
        return json.loads(output.read_text())


def tables():
    """Every table, recomputed from the result files."""
    result = {}
    for name, (base, runs, split) in stk_tables().items():
        result[name] = build({run: str(ROOT / stk_run(run)) for run in runs}, base, split)
    for name, (path, rule, base, runs) in per_track_tables().items():
        result[name] = report_of(csv_outcomes(path, rule, runs), base)
    for name, (base, runs, (path, rule, csv_runs)) in mixed_tables().items():
        reports = {run: outcomes(str(ROOT / stk_run(run)), tracks('unseen')) for run in runs}
        result[name] = report_of({**reports, **csv_outcomes(path, rule, csv_runs)}, base)
    for name, (base, runs) in mkw_tables().items():
        result[name] = mkw_summary(base, runs)
    return json.loads(json.dumps(result))


def differences(saved, fresh, path=''):
    """Where two tables differ, as paths; floats agree to 1e-9."""
    if isinstance(saved, dict) and isinstance(fresh, dict):
        keys = set(saved) | set(fresh)
        return [d for key in sorted(keys) for d in differences(saved.get(key), fresh.get(key), f'{path}/{key}')]
    if isinstance(saved, list) and isinstance(fresh, list) and len(saved) == len(fresh):
        return [d for i, (a, b) in enumerate(zip(saved, fresh)) for d in differences(a, b, f'{path}/{i}')]
    if isinstance(saved, float) and isinstance(fresh, (int, float)):
        return [] if math.isclose(saved, fresh, rel_tol=1e-9, abs_tol=1e-12) else [path]
    return [] if saved == fresh else [path]


BLOCK = re.compile(r'(<!-- table (\w+): ([^>]*?) -->\n)(.*?)(<!-- /table -->)', re.S)


def interval(value, bounds, digits=0, signed=False, scale=1):
    """A value and its interval, as 438 [351, 517] or +0.018 [-0.066, +0.097]."""
    sign = '+' if signed else ''
    one = lambda x: f'{x * scale:{sign}.{digits}f}'  # noqa: E731
    return f'{one(value)} [{one(bounds[0])}, {one(bounds[1])}]'


def stk_markdown(table, runs):
    """Rows of a SuperTuxKart table: completed starts and mean progress, and the paired difference from its base."""
    starts = table['runs'][runs[0]]['starts']
    if table.get('base') is None:
        tracks = list(table['per_track'][runs[0]])
        lines = [f'| Run | Completed, of {starts} | Mean progress (laps) | ' + ' | '.join(tracks) + ' |',
                 '|---|---|---|' + '---|' * len(tracks)]
        for run in runs:
            r, per = table['runs'][run], table['per_track'][run]
            cells = [f"{per[t]['completed']} of 20, {per[t]['mean_progress']:.2f}" for t in tracks]
            lines.append(f"| `{run}` | {interval(r['completed'], r['completed_interval'])} | "
                         f"{interval(r['mean_progress'], r['mean_progress_interval'], 3)} | " + ' | '.join(cells) + ' |')
        return lines
    base = table['base']
    lines = [f'| Run | Completed, of {starts} | Mean progress (laps) | Minus `{base}`: completed | '
             f'Minus `{base}`: progress |', '|---|---|---|---|---|']
    for run in runs:
        r, d = table['runs'][run], table['differences'].get(run)
        diff = ['', ''] if d is None else [interval(d['completed'], d['completed_interval'], signed=True),
                                           interval(d['mean_progress'], d['mean_progress_interval'], 3, True)]
        lines.append(f"| `{run}` | {interval(r['completed'], r['completed_interval'])} | "
                     f"{interval(r['mean_progress'], r['mean_progress_interval'], 3)} | {diff[0]} | {diff[1]} |")
    return lines


def mkw_markdown(table, runs):
    """Rows of a Mario Kart Wii table: starts that finish a lap on all 32 tracks and on each group of 16, mean
    progress, the paired difference from its base, and the three-lap races where they ran."""
    base, methods = table['base'], table['methods']
    races = any(methods[run].get('race') for run in runs)
    head = (f'| Method | Finish a lap, of 160 | Mean progress (%) | Easier 16, of 80 | Harder 16, of 80 | '
            f'Minus `{base}`: finish | Minus `{base}`: progress (points) |')
    lines = [head + (' Races finished, of 32 | Time over the CPU karts\' median |' if races else ''),
             '|---|---|---|---|---|---|---|' + ('---|---|' if races else '')]
    for run in runs:
        m, d = methods[run], table['differences'].get(run)
        a = m['all']
        cells = [f'`{run}`', interval(a['completed'], a['completed_interval']),
                 interval(a['mean_progress'], a['mean_progress_interval'], scale=100),
                 interval(m['easier']['completed'], m['easier']['completed_interval']),
                 interval(m['harder']['completed'], m['harder']['completed_interval'])]
        cells += ['', ''] if d is None else [interval(d['completed'], d['completed_interval'], signed=True),
                                             interval(d['mean_progress'], d['mean_progress_interval'], 0, True, 100)]
        if races:
            race = m.get('race')
            if race is None:
                cells += ['not run', '']
            else:
                rescued = race['finished'] - race['finished_without_rescue']
                cells.append(f"{race['finished']}" + (f' ({rescued} after a rescue)' if rescued else ''))
                timed = race['time_over_cpu_median']
                cells.append('' if timed is None else f"{timed:.2f} (on {race['timed_tracks']})")
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def markdown(saved, name, runs):
    """The Markdown rows of one table for these runs."""
    table = saved[name]
    return (mkw_markdown if 'methods' in table else stk_markdown)(table, runs)


def render(text, saved):
    """The text with every table block rewritten from the saved tables."""
    def block(match):
        rows = markdown(saved, match.group(2), match.group(3).split())
        return match.group(1) + '\n'.join(rows) + '\n' + match.group(5)
    return BLOCK.sub(block, text)


def documents():
    """The Markdown files that may hold table blocks."""
    return [ROOT / 'README.md', *sorted((ROOT / E).rglob('*.md'))]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, help='Write the tables here')
    parser.add_argument('--check', action='store_true',
                        help='Fail if experiments/tables.json differs from a recompute, or a document from the file')
    parser.add_argument('--docs', action='store_true', help='Rewrite the table blocks of the Markdown files')
    args = parser.parse_args()
    fresh = tables()
    if args.check:
        found = differences(json.loads((ROOT / E / 'tables.json').read_text()), fresh)
        if found:
            raise SystemExit(f'experiments/tables.json differs from a recompute at {len(found)} places: {found[:5]}')
        stale = [str(p.relative_to(ROOT)) for p in documents() if render(p.read_text(), fresh) != p.read_text()]
        if stale:
            raise SystemExit(f'table blocks differ from experiments/tables.json in {stale}; run with --docs')
        print(f'experiments/tables.json: {len(fresh)} tables agree with a recompute, and so do the documents')
    if args.output:
        args.output.write_text(json.dumps(fresh, indent=1) + '\n')
    if args.docs:
        for path in documents():
            text = path.read_text()
            if render(text, fresh) != text:
                path.write_text(render(text, fresh))
                print(f'rewrote the tables of {path.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
