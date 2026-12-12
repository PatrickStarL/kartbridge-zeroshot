"""Copy the Depth Anything and generated-track rows from runs/eval into results/depth_anything_rows.

Run from the repository root on the machine that holds runs/eval:

    python results/depth_anything_rows/make_results.py

The layout follows results/stk_reference and results/mkw_reference: per track the 20 starts of the 30 unseen
tracks (main score, and `<row>_2s` for the 2 s off-road rule), and per row the 160 Mario Kart Wii starts
(`tracks` and `tracks_more`, 16 tracks each, joined). Only the fields the summary reads are kept;
`copied_from` names the original.
"""
import json
from pathlib import Path

ROWS = ['jianuo_depth_anything', 'jianuo_dinov2_depth_anything', 'ref_b_dino', 'ref_d_mix', 'ref_d_proc253',
        'ref_d_proc1k']
SOURCE = Path('runs/eval')
TARGET = Path('results/depth_anything_rows')
STK_FIELDS = ['control', 'condition_id', 'completed', 'highest_progress', 'end_reason', 'steps']
MKW_FIELDS = ['savestate', 'perturb_action', 'completed', 'highest_progress', 'end_reason', 'steps', 'seconds']


def models(value, row):
    # The folders differ between the machines that evaluated; the row and the seed name the model.
    return [f'{row}/{Path(str(path)).name}' for path in (value if isinstance(value, list) else [value])]


def stk(name):
    paths = sorted((SOURCE / name).glob('*.json'))
    completed = 0
    for path in paths:
        run = json.loads(path.read_text())
        policy = [e for e in run['episodes'] if e.get('control', 'policy') == 'policy']
        completed += sum(bool(e['completed']) for e in policy)
        copy = {'copied_from': f'jianuo/contract-rows: runs/eval/{name}/{path.name}',
                **{key: run.get(key) for key in ('track', 'panel', 'offroad_seconds', 'teacher')},
                'road_model': models(run['road_model'], name.removesuffix('_2s')), 'speed': run.get('speed'), 'mirror': run.get('mirror'),
                'episodes': [{key: e.get(key) for key in STK_FIELDS} for e in run['episodes']]}
        target = TARGET / 'stk' / name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(copy, indent=1) + '\n')
    return len(paths), completed


def mkw(name):
    files = [f'tracks_{name}.json', f'tracks_more_{name}.json']
    runs = [json.loads((SOURCE / 'mkw' / file).read_text()) for file in files]
    first = runs[0]
    episodes = [{key: e.get(key) for key in MKW_FIELDS}
                for run in runs for e in run['episodes']]
    copy = {'copied_from': 'jianuo/contract-rows, Jianuo\'s machine: ' + ', '.join(f'runs/eval/mkw/{f}' for f in files),
            **{key: first.get(key) for key in ('game', 'controller', 'teacher')},
            'road_model': models(first['road_model'], name),
            **{key: first.get(key) for key in ('mirror', 'speed', 'stall_seconds', 'race')},
            'episodes': episodes}
    target = TARGET / 'mkw' / name / 'tracks.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(copy, indent=1) + '\n')
    return len(episodes), sum(bool(e['completed']) for e in episodes)


if __name__ == '__main__':
    for row in ROWS:
        print(row, 'stk %d tracks %d/600' % stk(row), '| 2s %d tracks %d/600' % stk(row + '_2s'),
              '| mkw %d starts, %d completed' % mkw(row))
