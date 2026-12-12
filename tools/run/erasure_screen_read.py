#!/usr/bin/env python3
"""Read the track-erasure screen (tools/run/erasure_screen.sh) by the rule written before its runs.

For each arm against its control: the agreement of the greedy action with the rule (within one level, on-road
frames, averaged over tracks) on the 30 unseen tracks and on every 8th training track, the linear track identity,
the paired difference on the 30 unseen tracks with its 95% interval over tracks, and the three checks of the rule:
each seed at least 90% of its control's seed on the training tracks; the three seeds' mean on the unseen tracks
above the control's best seed; for the confusion head and LEACE, track identity below the control's in each seed.

python tools/run/erasure_screen_read.py --output runs/studies/erasure_screen.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from kartbridge.contract import load as load_contract

# Arm, its control, and whether the rule asks that it lower track identity.
ARMS = [('track_detach', None, False), ('track_confuse', 'track_detach', True), ('track_same', 'track_detach', False),
        ('mask_background', 'track_detach', False), ('erase_none', 'track_detach', False),
        ('erase_leace', 'erase_none', True), ('erase_random', 'erase_none', False)]
SEEDS = (831, 832, 833)


def agreement(path):
    tracks = json.loads(path.read_text())['tracks']
    return {t: v['greedy_within_one_level_of_rule'] for t, v in tracks.items() if v.get('frames')}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--studies', type=Path, default=Path('runs/studies'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    interval = load_contract('evaluation')['stk']['interval']
    runs = {}
    for arm, _, _ in ARMS:
        for seed in SEEDS:
            name = f'contract_{arm}_seed{seed}'
            unseen = agreement(args.studies / 'q_probe' / f'{name}_unseen.json')
            train = agreement(args.studies / 'q_probe' / f'{name}_train.json')
            identity = json.loads((args.studies / 'track_identity' / f'{name}.json').read_text())['linear_identity']
            runs[arm, seed] = {'unseen_tracks': unseen, 'unseen': float(np.mean(list(unseen.values()))),
                               'train': float(np.mean(list(train.values()))), 'identity': identity}
    report = {}
    for arm, control, erases in ARMS:
        row = {key: [runs[arm, s][key] for s in SEEDS] for key in ('unseen', 'train', 'identity')}
        if control:
            tracks = sorted(runs[control, SEEDS[0]]['unseen_tracks'])
            diff = np.array([np.mean([runs[arm, s]['unseen_tracks'][t] - runs[control, s]['unseen_tracks'][t]
                                      for s in SEEDS]) for t in tracks])
            draws = np.random.default_rng(interval['seed']).integers(0, len(tracks), (interval['draws'], len(tracks)))
            low, high = np.percentile(diff[draws].mean(1), [50 - 50 * interval['level'], 50 + 50 * interval['level']])
            row.update(control=control, difference=float(diff.mean()), interval=[float(low), float(high)],
                       tracks_higher=int((diff > 0).sum()), tracks_lower=int((diff < 0).sum()),
                       guard=all(runs[arm, s]['train'] >= 0.9 * runs[control, s]['train'] for s in SEEDS),
                       above_best_control_seed=bool(np.mean(row['unseen']) > max(runs[control, s]['unseen'] for s in SEEDS)),
                       identity_lower=all(runs[arm, s]['identity'] < runs[control, s]['identity'] for s in SEEDS) if erases else None)
        report[arm] = row
        line = (f"{arm:16s} unseen {' '.join(f'{100 * u:.1f}' for u in row['unseen'])} (mean {100 * np.mean(row['unseen']):.1f}),"
                f" training {100 * np.mean(row['train']):.1f}, identity {np.mean(row['identity']):.3f}")
        if control:
            line += (f"; against {control}: {100 * row['difference']:+.1f} points [{100 * row['interval'][0]:+.1f},"
                     f" {100 * row['interval'][1]:+.1f}], {row['tracks_higher']} tracks higher, {row['tracks_lower']} lower;"
                     f" guard {row['guard']}, above the control's best seed {row['above_best_control_seed']}"
                     + (f", identity lower {row['identity_lower']}" if erases else ''))
        print(line)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
