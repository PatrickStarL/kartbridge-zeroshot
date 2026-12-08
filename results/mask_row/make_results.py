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
RULES = [('main', '', '主规则'), ('2s', '_2s', '2 秒规则')]
REASONS = ['completed', 'stalled', 'teleport', 'offroad', 'time_limit']
GROUPS = [('builtin_heldout', '内置未见'), ('heldout_addons', '附加未见'), ('student_train_tracks', '训练验证段')]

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


L = ['# 掩码读路实验结果（分支 `ding-mask-row`）', '',
     '五个实验在 30 条未见赛道上的闭环结果、配对比较和离线筛查。每条赛道 20 个起点，共 600 个；主规则和 2 秒规则各跑一次。实验设置和讨论见 [PLAN.md](../../docs/team/ding/PLAN.md)。', '',
     '本目录由 `make_results.py` 从实例结果的本地备份生成（`runs/eval/`、`runs/studies/`，备份里的 `kb_manifest.sha256` 记了每个源文件的 sha256）。改数字要先改这里的文件。', '',
     '## 闭环总分', '']
L += table(['实验', '主规则完成数', '主规则平均进度', '2 秒规则完成数', '2 秒规则平均进度'],
           [[num + ' ' + name] + run_cells('main', name) + run_cells('2s', name) for num, name, _ in EXPS])
L += ['', '## 配对比较', '', '区间不含 0 的加粗。前四行以实验 2 为基线（`--base scratch`），最后一行以实验 1 为基线（`--base mask`）。', '']
pairs = [('mask', 'scratch'), ('original', 'scratch'), ('seg_only', 'scratch'), ('dinov2', 'scratch'), ('seg_only', 'mask')]
L += table(['比较', '主规则完成数', '主规则平均进度', '2 秒规则完成数', '2 秒规则平均进度'],
           [[NUM[a] + ' − ' + NUM[b]] + gap_cells('main', (a, b)) + gap_cells('2s', (a, b)) for a, b in pairs])
L += ['', '## 每局的结束原因', '']
for rule, _, label in RULES:
    body = []
    for num, name, _ in EXPS:
        sel = [by[(rule, name, t)] for t in tracks]
        body.append([num + ' ' + name, sum(r['completed'] for r in sel)] + [sum(r[k] for r in sel) for k in REASONS[1:]])
    L += ['**' + label + '**', ''] + table(['实验'] + REASONS, body) + ['']
straight = [o['straight_regret'] for o in off]
L += ['## 离线 regret（两个种子平均）', '',
      'regret 越低越好。一直直行的 regret 是 %.3f 到 %.3f。实验 3 直接出转向，没有道路读数，不做这一步。每个种子的数字在 `offline_regret.csv`。' % (min(straight), max(straight)), '']
ens = {(o['name'], o['frames'], o['group']): o['regret'] for o in off if o['model'] == 'ensemble'}
L += table(['实验'] + [f + ' 帧，' + g for f in ('rule', 'own') for _, g in GROUPS],
           [[num + ' ' + name] + ['%.3f' % ens[(name, f, g)] for f in ('rule', 'own') for g, _ in GROUPS]
            for num, name, _ in EXPS if name != 'original'])
L += ['', '## 逐赛道完成数（每格满分 20）', '']
L += table(['赛道'] + [label + ' ' + num for _, _, label in RULES for num, _, _ in EXPS],
           [[t] + [by[(rule, name, t)]['completed'] for rule, _, _ in RULES for _, name, _ in EXPS] for t in tracks])
L += ['', '平均进度和结束原因在 `per_track.csv`。', '',
      '## 注意', '',
      '- 实验 3 只有种子 831 一个模型，没有镜像平均，最后一段在 251 条赛道上训练（sand-road-way 和 chemisay 崩溃后被移出）。实验 1、2、4、5 是种子 831 和 832 两个模型取平均，并开镜像平均。',
      '- 这 30 条赛道在探索阶段用来挑过方法，算开发集。',
      '- 同一条赛道的 20 个起点结果高度相关。区间按赛道重抽（抽样次数、置信水平和种子见 `configs/contract/evaluation.json`），所以比按起点算的区间宽。',
      '- 实验 5 和 qilin 在 release v1 帧上用同一配方得到的 440/600 不能直接比（CONTRACT.md 4.1）。',
      '- 实验 4 的主规则闭环和实验 5 的训练共用一块 GPU，墙钟时间变长，但闭环同步步进，决策不受影响。', '',
      '## 文件', '',
      '- `per_track.csv`：每行是一个规则、一个实验、一条赛道，列出起点数、完成数、平均最高进度和各结束原因的局数。',
      '- `offline_regret.csv`：实验 1、2、4、5，rule 帧和 own 帧，三组赛道，每个种子和两个种子平均的 regret 与一致率，以及一直直行和老师按 14 m/s 开的 regret。',
      '- `paired_report/`：`stk_algo.eval.report` 的原始输出。`five_*.txt` 以 scratch 为基线，`mask_vs_seg_only_*.txt` 以 mask 为基线。',
      '- `make_results.py`：生成本目录。用法 `python results/mask_row/make_results.py <备份目录>`，备份目录要有 `runs/eval/` 和 `runs/studies/`，结构和实例上的 `runs/` 一样。', '']
with open(out / 'summary.md', 'w', encoding='utf-8', newline=NL) as f:
    f.write(NL.join(L))
print('per_track rows', len(rows), 'offline rows', len(off), 'reports', len(list(report_dir.glob('*.txt'))))
