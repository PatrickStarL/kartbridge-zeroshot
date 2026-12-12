"""Build results/mask_row from a copy of the instance's runs/: per-track outcomes, offline regret, the paired reports and summary.md.

Usage: python results/mask_row/make_results.py <backup folder> [output folder]
The backup folder holds runs/eval/ and runs/studies/ laid out as on the instance.
"""
import collections
import csv
import json
import re
import shutil
import sys
from pathlib import Path

NL = chr(10)
backup = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent

EXPS = [('1', 'mask', 'mask'), ('2', 'scratch', 'scratch'), ('3', 'original', 'contract_original_seed831'),
        ('4', 'seg_only', 'seg_only'), ('5', 'dinov2', 'dinov2')]
NUM = {name: num for num, name, _ in EXPS}
RULES = [('main', '', 'Main rule'), ('2s', '_2s', '2 s rule')]
REASONS = ['completed', 'stalled', 'teleport', 'offroad', 'time_limit']
GROUPS = [('builtin_heldout', 'built-in unseen'), ('heldout_addons', 'add-on unseen'), ('student_train_tracks', 'training, validation part')]

RUN = re.compile(r'^(\S+) +completed (\d+)/(\d+) \[(-?\d+), (-?\d+)\] +mean progress ([\d.]+) \[([\d.]+), ([\d.]+)\]')
GAP = re.compile(r'^(\S+) - (\S+): completed ([-+]\d+) \[([-+]\d+), ([-+]\d+)\], mean progress ([-+][\d.]+) \[([-+][\d.]+), ([-+][\d.]+)\]')
HEAD = re.compile(r'^([a-z_]+): ([0-9]+) tracks, ([0-9]+) frames; regret of driving straight ([0-9.]+), of the teacher at 14 m/s ([0-9.]+)')
MODEL = re.compile(r'^ +(seed[0-9]+[.]pt|mean of 2 road models) +regret ([0-9.]+) agree ([0-9.]+)')

# Per track: one row per rule, experiment and track.
rows = []
for rule, suffix, _ in RULES:
    for num, name, folder in EXPS:
        files = sorted((backup / 'runs' / 'eval' / (folder + suffix)).glob('*.json'))
        assert len(files) == 30, (folder + suffix, len(files))
        for path in files:
            episodes = json.loads(path.read_text(encoding='utf-8'))['episodes']
            reasons = collections.Counter(e['end_reason'] for e in episodes)
            assert set(reasons) <= set(REASONS), (path, reasons)
            row = {'rule': rule, 'experiment': num, 'name': name, 'track': path.stem, 'starts': len(episodes),
                   'completed': sum(bool(e['completed']) for e in episodes),
                   'mean_progress': round(sum(e['highest_progress'] for e in episodes) / len(episodes), 4)}
            for reason in REASONS[1:]:
                row[reason] = reasons.get(reason, 0)
            rows.append(row)
out.mkdir(parents=True, exist_ok=True)
with open(out / 'per_track.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=NL)
    writer.writeheader()
    writer.writerows(rows)
by = {(r['rule'], r['name'], r['track']): r for r in rows}
tracks = sorted({r['track'] for r in rows})

# Paired reports, copied as they are, then parsed.
report_dir = out / 'paired_report'
report_dir.mkdir(exist_ok=True)
for path in sorted((backup / 'runs' / 'studies' / 'report').glob('*.txt')):
    shutil.copyfile(path, report_dir / path.name)


def parse(name):
    runs, gaps = {}, {}
    for line in (report_dir / name).read_text(encoding='utf-8').splitlines():
        m = RUN.match(line)
        if m:
            runs[m.group(1)] = m.groups()[1:]
            continue
        m = GAP.match(line)
        if m:
            gaps[(m.group(1), m.group(2))] = m.groups()[2:]
    return runs, gaps


runs_of, gaps_of = {}, {}
for rule, _, _ in RULES:
    five_runs, five_gaps = parse('five_' + rule + '.txt')
    _, mask_gaps = parse('mask_vs_seg_only_' + rule + '.txt')
    runs_of[rule] = five_runs
    gaps_of[rule] = {**five_gaps, **mask_gaps}
    for num, name, _ in EXPS:
        total = sum(by[(rule, name, t)]['completed'] for t in tracks)
        assert total == int(five_runs[name][0]), ('per-track total disagrees with the report', rule, name, total)

# Offline regret of the four road models.
off = []
for num, name, folder in EXPS:
    if name == 'original':
        continue
    for frames, suffix in [('rule', ''), ('own', '_own')]:
        group = None
        log = backup / 'runs' / 'studies' / 'offline_regret' / (folder + suffix + '.log')
        for line in log.read_text(encoding='utf-8', errors='replace').splitlines():
            m = HEAD.match(line)
            if m:
                group = m.groups()
                continue
            m = MODEL.match(line)
            if m and group:
                off.append({'experiment': num, 'name': name, 'frames': frames, 'group': group[0],
                            'tracks': int(group[1]), 'frame_count': int(group[2]),
                            'straight_regret': float(group[3]), 'teacher_14ms_regret': float(group[4]),
                            'model': 'ensemble' if m.group(1).startswith('mean') else m.group(1).replace('.pt', ''),
                            'regret': float(m.group(2)), 'agree': float(m.group(3))})
assert len(off) == 4 * 2 * 3 * 3, len(off)
with open(out / 'offline_regret.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(off[0]), lineterminator=NL)
    writer.writeheader()
    writer.writerows(off)


# summary.md
def run_cells(rule, name):
    c, s, lo, hi, p, plo, phi = runs_of[rule][name]
    return [c + '/' + s + ' [' + lo + ', ' + hi + ']', p + ' [' + plo + ', ' + phi + ']']


def gap_cells(rule, key):
    c, lo, hi, p, plo, phi = gaps_of[rule][key]
    a = c + ' [' + lo + ', ' + hi + ']'
    b = p + ' [' + plo + ', ' + phi + ']'
    if float(lo) > 0 or float(hi) < 0:
        a = '**' + a + '**'
    if float(plo) > 0 or float(phi) < 0:
        b = '**' + b + '**'
    return [a, b]


def table(header, body):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in body]
    return lines


L = ['# Road readers with segmentation masks, on release v2', '',
     'Closed-loop results, paired comparisons and the offline screen of five road readers on the 30 unseen tracks. Twenty starts a track, 600 in all; the main rule and the 2 s rule ran once each. The readers: 1 `mask`, a network trained from scratch on RGB and segmentation masks; 2 `scratch`, the same on RGB alone; 3 `original`, the original BTR learner, which steers from the frames without a road reading; 4 `seg_only`, masks alone; 5 `dinov2`, RGB through frozen DINOv2. All train on release v2, the six kinds of frames collected again with masks.', '',
     "This folder is built by `make_results.py` from a local copy of the instance's results (`runs/eval/`, `runs/studies/`; `kb_manifest.sha256` in the copy holds the SHA-256 of every source file). A number here changes only through those files.", '',
     '## Closed-loop totals', '']
L += table(['Experiment', 'Main rule: completed', 'Main rule: mean progress', '2 s rule: completed', '2 s rule: mean progress'],
           [[num + ' ' + name] + run_cells('main', name) + run_cells('2s', name) for num, name, _ in EXPS])
L += ['', '## Paired comparisons', '', 'Bold where the interval excludes 0. The first four rows take experiment 2 as the base (`--base scratch`), the last row experiment 1 (`--base mask`).', '']
pairs = [('mask', 'scratch'), ('original', 'scratch'), ('seg_only', 'scratch'), ('dinov2', 'scratch'), ('seg_only', 'mask')]
L += table(['Comparison', 'Main rule: completed', 'Main rule: mean progress', '2 s rule: completed', '2 s rule: mean progress'],
           [[NUM[a] + ' − ' + NUM[b]] + gap_cells('main', (a, b)) + gap_cells('2s', (a, b)) for a, b in pairs])
L += ['', '## How each start ended', '']
for rule, _, label in RULES:
    body = []
    for num, name, _ in EXPS:
        sel = [by[(rule, name, t)] for t in tracks]
        body.append([num + ' ' + name, sum(r['completed'] for r in sel)] + [sum(r[k] for r in sel) for k in REASONS[1:]])
    L += ['**' + label + '**', ''] + table(['Experiment'] + REASONS, body) + ['']
straight = [o['straight_regret'] for o in off]
L += ['## Offline regret (mean of two seeds)', '',
      'Lower is better. Driving straight has a regret of %.3f to %.3f. Experiment 3 steers directly and gives no road reading, so it has no regret. The numbers per seed are in `offline_regret.csv`.' % (min(straight), max(straight)), '']
ens = {(o['name'], o['frames'], o['group']): o['regret'] for o in off if o['model'] == 'ensemble'}
L += table(['Experiment'] + [f + ' frames, ' + g for f in ('rule', 'own') for _, g in GROUPS],
           [[num + ' ' + name] + ['%.3f' % ens[(name, f, g)] for f in ('rule', 'own') for g, _ in GROUPS]
            for num, name, _ in EXPS if name != 'original'])
L += ['', '## Completed starts per track (out of 20)', '']
L += table(['Track'] + [label + ' ' + num for _, _, label in RULES for num, _, _ in EXPS],
           [[t] + [by[(rule, name, t)]['completed'] for rule, _, _ in RULES for _, name, _ in EXPS] for t in tracks])
L += ['', 'Mean progress and end reasons are in `per_track.csv`.', '',
      '## Notes', '',
      '- Experiment 3 has one model, seed 831, without mirror averaging; its last stage trained on 251 tracks (sand-road-way and chemisay were removed after they crashed). Experiments 1, 2, 4 and 5 average the models of seeds 831 and 832, with mirror averaging.',
      '- These 30 tracks were used to choose methods during the exploration, so they are a development set.',
      '- The 20 starts of a track are highly correlated. The intervals resample tracks (the number of draws, the confidence level and the seed are in `configs/contract/evaluation.json`), so they are wider than intervals over starts.',
      '- Experiment 5 cannot be compared directly with the 440/600 that the same recipe reached on release v1 frames (CONTRACT.md 4.1).',
      "- Experiment 4's main-rule closed loop shared one GPU with experiment 5's training. That lengthened the wall-clock time; the closed loop steps in lockstep, so the decisions are unaffected.", '',
      '## Files', '',
      '- `per_track.csv`: one row per rule, experiment and track, with the starts, the completed starts, the mean highest progress and the count of each end reason.',
      '- `offline_regret.csv`: experiments 1, 2, 4 and 5, rule and own frames, three groups of tracks; regret and agreement per seed and for the mean of two seeds, and the regret of driving straight and of the teacher at 14 m/s.',
      '- `paired_report/`: the raw output of `kartbridge.eval.report`. `five_*.txt` take scratch as the base, `mask_vs_seg_only_*.txt` mask.',
      '- `make_results.py`: builds this folder. Usage: `python results/mask_row/make_results.py <backup folder>`; the backup folder holds `runs/eval/` and `runs/studies/`, laid out as `runs/` on the instance.', '']
with open(out / 'summary.md', 'w', encoding='utf-8', newline=NL) as f:
    f.write(NL.join(L))
print('per_track rows', len(rows), 'offline rows', len(off), 'reports', len(list(report_dir.glob('*.txt'))))
