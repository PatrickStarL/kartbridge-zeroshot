"""Train one BTR policy on the tracks of a split, with balanced valid transitions across them.

A pixel policy reads the frames; a teacher (source.observation: geometry) reads the true road ahead and its speed and
renders nothing. The config names the split, the augmentations and the per-episode conditions (configs/*.yaml).

uv run python -m kartbridge.rl.train --config configs/btr_rgb_contract.yaml --seed 831 --output runs/rl/contract_seed831
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..env.geometry import GEOMETRY_SIZE, LOOKAHEADS, road_ahead
from ..env.source import PLACEMENT_DRAWS, PlacementError, SourceEnv
from ..runtime import ROOT, load_config, save_policy, trim_episode_log
from .learner import Learner
from .replay import NStep, Replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/btr_rgb.yaml')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--steps', type=int, help='Total decisions; default: training.budget')
    parser.add_argument('--device', help='auto, cpu or cuda:0')
    parser.add_argument('--tracks', nargs='+',
                        help="These tracks instead of the config's split: a quick check, not a result of the method")
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true',
                        help='Continue the run in --output from its last saved policy, after it died')
    args = parser.parse_args()
    config = load_config(args.config, args.device)
    if args.tracks:
        config['source']['train_tracks'] = args.tracks
    if args.seed is not None:
        config['seed'] = args.seed
    if args.steps is not None:
        config['training']['budget'] = args.steps
    cfg = config['training']
    if cfg['budget'] <= 0:
        parser.error('--steps must be positive')
    output = args.output or Path(f'runs/rl/{args.config.stem}_seed{config["seed"]}')
    # The folder may exist already (tools/run/night_run.sh keeps the log in it); a run in it is only continued.
    if (output / 'policy.pt').exists() and not args.resume:
        parser.error(f'{output} already holds a run; pass --resume to continue it')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    learner = Learner(config)
    source = config['source']
    # With a road head, every stored row carries the road ahead at its observation as a label.
    labelled = bool(cfg.get('road_head'))
    if source.get('observation') == 'geometry':
        # A teacher: the replay keeps the state vectors, one per decision.
        frame_size = GEOMETRY_SIZE
        replay = Replay(cfg['replay_capacity'], (frame_size,), 1, cfg['per_alpha'], dtype=np.float32)
    else:
        replay = Replay(cfg['replay_capacity'], (3, source['height'], source['width']), source['history'],
                        cfg['per_alpha'], points_shape=(len(LOOKAHEADS), 2) if labelled else None)
        frame_size = 3
    nstep = NStep(cfg['n_step'], cfg['gamma'])
    track_steps = {track: {'decisions': 0, 'valid': 0} for track in source['train_tracks']}
    steps = valid_steps = inserts = episode = 0
    if args.resume:
        saved = torch.load(output / 'policy.pt', map_location=config['network']['device'])
        learner.load(saved)
        steps, valid_steps, track_steps = saved['env_steps'], saved['valid_steps'], saved['track_steps']
        episode = trim_episode_log(output / 'episodes.jsonl', steps)
        # Third-party tracks can crash the simulator. The track the run died on is left out from here on.
        # A run that ended normally removed the file, and continues with every track when it is given more steps.
        if (output / 'current_track').exists():
            del track_steps[(output / 'current_track').read_text()]
        print(f'Resumed at {steps} decisions with {len(track_steps)} tracks', flush=True)
    episode_return = 0.
    attachments, center_ratios = set(), []
    metrics = {}
    env = SourceEnv(source)

    def reset():
        nonlocal episode, episode_return, attachments, center_ratios
        episode += 1
        episode_return = 0.
        attachments, center_ratios = set(), []
        track = min(track_steps, key=lambda name: track_steps[name]['valid'])
        (output / 'current_track').write_text(track)
        if not source['random_starts']:
            return env.reset(seed=config['seed'] + episode - 1, options={'track': track})
        for _ in range(PLACEMENT_DRAWS):
            options = {'track': track, 'start_fraction': float(rng.random())}
            try:
                return env.reset(seed=config['seed'] + episode - 1, options=options)
            except PlacementError:
                # Some stretches of a track refuse a placed start; draw another one.
                continue
        # Every draw has the episode's kart, and a kart can fail to reach a track's start line at all. Ending the run
        # here has tools/run/night_run.sh resume it without this track.
        raise RuntimeError(f'{track}: no placed start in {PLACEMENT_DRAWS} draws')

    try:
        observation, info = reset()
        # The replay keeps single frames; a transition names the newest frame of each of its observations.
        frame = replay.add_frame(observation[-frame_size:], starts_episode=True)
        with (output / 'episodes.jsonl').open('a') as episodes:
            while steps < cfg['budget']:
                action, _ = learner.action(observation, valid_steps, rng)
                points = road_ahead(env, info) if labelled else None
                if labelled and not np.isfinite(points).all():
                    print(f'Road label not finite on {info["track"]} at {info["raw_distance"]:.1f} m', flush=True)
                next_observation, reward, terminated, truncated, info = env.step(action)
                next_frame = replay.add_frame(next_observation[-frame_size:])
                steps += 1
                track_steps[info['track']]['decisions'] += 1
                episode_return += reward
                attachments.add(info['attachment'])
                if 'center_ratio' in info:
                    center_ratios.append(info['center_ratio'])
                if info['valid_transition']:
                    valid_steps += 1
                    track_steps[info['track']]['valid'] += 1
                    # With completion_is_terminal false the value does not end at a completed lap: the row
                    # bootstraps from the last frame, as it does at a time limit.
                    ends_value = terminated and (cfg.get('completion_is_terminal', True)
                                                 or info['end_reason'] != 'completed')
                    rows = nstep.append(frame, action, reward, next_frame,
                                        ends_value, terminated or truncated, episode, points)
                else:
                    rows = nstep.flush()
                for row in rows:
                    replay.append(row)
                    inserts += 1
                    if inserts >= cfg['learning_starts'] and (inserts - cfg['learning_starts']) % cfg['update_every'] == 0:
                        metrics = learner.update(replay, rng)
                observation, frame = next_observation, next_frame
                if terminated or truncated:
                    episodes.write(json.dumps({'env_steps': steps, 'episode': episode, 'track': info['track'],
                                               'return': episode_return, 'steps': info['decision_id'],
                                               'highest_progress': info['highest_progress'],
                                               'end_reason': info['end_reason'],
                                               # What bananas attached during the episode, and at its end.
                                               'attachments': sorted(attachments - {'NOTHING'}),
                                               'attachment_at_end': info['attachment'],
                                               'kart': info['kart'], 'action_delay': info['action_delay'],
                                               'opponents': info['opponents'],
                                               'mean_center_ratio': float(np.mean(center_ratios)) if center_ratios
                                               else None}) + '\n')
                    episodes.flush()
                    if steps < cfg['budget']:
                        observation, info = reset()
                        frame = replay.add_frame(observation[-frame_size:], starts_episode=True)
                if steps % 1000 == 0:
                    print(json.dumps({'env_steps': steps, 'valid_steps': valid_steps,
                                      'grad_steps': learner.grad_steps, 'track_steps': track_steps,
                                      'loss': metrics.get('loss'), 'road_loss': metrics.get('road_loss')}),
                          flush=True)
                if steps % cfg['checkpoint_every'] == 0:
                    save_policy(output / 'policy.pt', config, learner, steps, valid_steps, track_steps)
    except KeyboardInterrupt:
        print('Interrupted; saving the current policy.', flush=True)
    finally:
        save_policy(output / 'policy.pt', config, learner, steps, valid_steps, track_steps)
        env.close()
    (output / 'current_track').unlink()
    print(f'Checkpoint: {output / "policy.pt"}; decisions={steps}, updates={learner.grad_steps}', flush=True)


if __name__ == '__main__':
    main()
