"""Recompute every table of experiments/ from the saved per-track and per-start results, without the simulator.

Each table is a report of kartbridge.eval.report (SuperTuxKart) or of tools/mkw/report.py summary (Mario Kart Wii)
over result folders under experiments/. The tables are written to experiments/tables.json, which the experiments'
READMEs quote; --check recomputes them and fails if the saved file differs. Run from the repository root.

uv run python tools/run/tables.py --check
uv run python tools/run/tables.py --output experiments/tables.json
"""
import argparse
import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from kartbridge.eval.report import build  # noqa: E402

E = 'experiments'
STK = {
    'main': f'{E}/main_method/results/stk',
    'variants': f'{E}/road_reader_variants/results/stk',
    'ablations': f'{E}/ablations/results/stk',
    'baselines': f'{E}/baselines/results/stk',
    'depth': f'{E}/depth_anything/results/stk',
    'generated': f'{E}/generated_tracks/results/stk',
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
        # Two-seed methods against the main method's seeds 831 and 832.
        'stk_unseen_two_seeds': ('contract_2seeds', ['contract_2seeds', 'ablation_kinds', *DEPTH_ROWS, *E1_ROWS],
                                 'unseen'),
        # The 2 s rule, against the main method's four seeds under the same rule.
        'stk_unseen_2s': ('contract_2s', ['contract_2s', *[f'{row}_2s' for row in DEPTH_ROWS + E1_ROWS]], 'unseen'),
        # The rows with generated tracks against DINOv2 trained on the same E1 collection.
        'stk_unseen_e1': ('e1_dinov2', E1_ROWS, 'unseen'),
        # The depth and E1 rows against the final four, a reference with four seeds.
        'stk_unseen_vs_final': ('final_280x150', ['final_280x150', *DEPTH_ROWS, *E1_ROWS], 'unseen'),
        # The final test tracks, scored once.
        'stk_test': (None, ['contract_test'], 'test'),
    }


def mkw_tables():
    """The Mario Kart Wii tables: each a base and its runs as name=folder."""
    comparison = f'{MKW}/comparison'
    main = ['final', 'contract', 'varied', 'oracle', 'btr253', 'btr3', 'minimap_graph', 'straight', 'random']
    rows = [f'{row}={E}/depth_anything/results/mkw/{row}' for row in DEPTH_ROWS]
    rows += [f'{row}={E}/generated_tracks/results/mkw/{row}' for row in E1_ROWS]
    return {
        'mkw': ('final', [f'{name}={comparison}/{name}' for name in main]),
        'mkw_depth_and_e1': ('contract', [f'contract={comparison}/contract', f'final={comparison}/final', *rows]),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, help='Write the tables here')
    parser.add_argument('--check', action='store_true', help='Fail if experiments/tables.json differs from a recompute')
    args = parser.parse_args()
    fresh = tables()
    if args.check:
        found = differences(json.loads((ROOT / E / 'tables.json').read_text()), fresh)
        if found:
            raise SystemExit(f'experiments/tables.json differs from a recompute at {len(found)} places: {found[:5]}')
        print(f'experiments/tables.json: {len(fresh)} tables agree with a recompute')
    if args.output:
        args.output.write_text(json.dumps(fresh, indent=1) + '\n')


if __name__ == '__main__':
    main()
