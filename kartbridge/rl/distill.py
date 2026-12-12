"""Distil the teacher, which reads the road geometry, into a student that reads frames, on the student's own states.

The student drives (after a short start in which the teacher does), and at every state it reaches the teacher's
policy, softmax(Q / temperature), is stored as the label of that frame, with the road ahead as a second label. The
student learns from these frames while it drives: DAgger, with the data kept in a ring. It trains with the contract's
augmentations named in distill.augment and drives the contract's per-episode conditions (source.conditions).

uv run python -m kartbridge.rl.distill --config configs/distill_student.yaml \
    --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt --output runs/student/seed831
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from ..data.augment import Augmentations
from ..env.geometry import LOOKAHEADS, POINT_SCALE, geometry_state, road_ahead
from ..env.source import PLACEMENT_DRAWS, PlacementError, SourceEnv
from ..models.network import ImpalaCNNBlock
from ..models.road_model import road_head
from ..runtime import configure, load_config, trim_episode_log
from .learner import PolicyOnly


class StudentNet(nn.Module):
    """The convolutional trunk of the BTR network with two heads: steering logits, and the road ahead."""

    def __init__(self, config):
        super().__init__()
        network = config['network']
        norm = torch.nn.utils.parametrizations.spectral_norm
        size = network['model_size']
        depths = [3 * config['source']['history'], 16 * size, 32 * size, 32 * size]
        self.conv = nn.Sequential(
            *(ImpalaCNNBlock(depths[i], depths[i + 1], norm_func=norm) for i in range(3)),
            nn.AdaptiveMaxPool2d((6, 6)), nn.ReLU())
        self.policy = nn.Sequential(
            nn.Linear(32 * size * 6 * 6, network['linear_size']), nn.ReLU(),
            nn.Linear(network['linear_size'], len(config['source']['steering'])))
        self.road = road_head(network)

    def forward(self, observation):
        features = self.conv(observation.float() / 255).flatten(1)
        return self.policy(features), self.road(features).reshape(-1, len(LOOKAHEADS), 2)


class StudentPolicy:
    """Frames -> the most likely steering level; what the evaluation drives with."""

    def __init__(self, config, weights):
        self.device = config['network']['device']
        self.network = StudentNet(config).to(self.device)
        self.network.load_state_dict(weights)
        self.network.eval()

    @torch.inference_mode()
    def action(self, observation):
        tensor = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        # Spectral normalization would otherwise recompute every weight at each decision.
        with parametrize.cached():
            logits, _ = self.network(tensor)
        return int(logits.argmax(1).item())


class LabelledFrames:
    """A ring of single frames with the labels of the observation each one ends.

    A sample is the stack of `history` frames that ends at a stored frame, built as the environment builds it: at
    the start of an episode the first frame is repeated.
    """

    def __init__(self, capacity, frame_shape, history, actions):
        self.capacity, self.history = capacity, history
        self.frames = np.empty((capacity, *frame_shape), dtype=np.uint8)
        self.first = np.empty(capacity, dtype=np.int64)
        self.targets = np.empty((capacity, actions), dtype=np.float32)
        self.points = np.empty((capacity, len(LOOKAHEADS), 2), dtype=np.float32)
        self.count = 0
        self.episode_first = 0

    def add(self, frame, starts_episode, target, points, track=None):
        """`track` is not used: the ring keeps frames in the order they come, whatever their track."""
        number = self.count
        if starts_episode:
            self.episode_first = number
        slot = number % self.capacity
        self.frames[slot], self.first[slot] = frame, self.episode_first
        self.targets[slot], self.points[slot] = target, points
        self.count += 1

    def sample(self, batch_size, rng):
        # The newest frames whose whole stack is still in the ring.
        oldest = max(0, self.count - self.capacity + self.history - 1)
        numbers = rng.integers(oldest, self.count, batch_size)
        slots = numbers % self.capacity
        back = np.arange(self.history - 1, -1, -1)
        stacked = np.maximum(numbers[:, None] - back, self.first[slots][:, None]) % self.capacity
        observations = self.frames[stacked].reshape(batch_size, -1, *self.frames.shape[2:])
        return observations, self.targets[slots], self.points[slots]


def mirror_labels(frames, targets, points, flip):
    """Flip the chosen samples left to right: the frames, the steering distribution and the road's lateral side."""
    frames = torch.where(flip[:, None, None, None], frames.flip(-1), frames)
    targets = torch.where(flip[:, None], targets.flip(-1), targets)
    lateral = torch.where(flip[:, None], -points[..., 0], points[..., 0])
    return frames, targets, torch.stack((lateral, points[..., 1]), dim=-1)


def update(student, optimizer, labelled, cfg, rng, generator, augmentations, device):
    """One gradient step on a batch of labelled frames."""
    student.train()
    observations, targets, points = labelled.sample(cfg['batch_size'], rng)
    frames = torch.as_tensor(observations, device=device)
    targets = torch.as_tensor(targets, device=device)
    points = torch.as_tensor(points, device=device)
    if augmentations.mirror:
        flip = torch.rand(len(frames), generator=generator, device=device) < 0.5
        frames, targets, points = mirror_labels(frames, targets, points, flip)
    frames = augmentations(frames, generator)
    logits, predicted = student(frames)
    # Cross-entropy against the teacher's whole distribution, not only its argmax.
    action_loss = -(targets * F.log_softmax(logits, dim=1)).sum(1).mean()
    finite = torch.isfinite(points).flatten(1).all(1)
    per_row = F.smooth_l1_loss(predicted, torch.nan_to_num(points) / POINT_SCALE, reduction='none').mean((1, 2))
    road_loss = (per_row * finite).sum() / finite.sum().clamp(min=1)
    loss = action_loss + cfg['road_weight'] * road_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    agreement = (logits.argmax(1) == targets.argmax(1)).float().mean()
    return {'action_loss': float(action_loss), 'road_loss': float(road_loss), 'agreement': float(agreement)}


def save_student(path, config, student, steps, updates, track_steps, teacher):
    temporary = path.with_suffix('.tmp')
    portable = json.loads(json.dumps(config))
    portable['source']['asset_root'] = 'assets/stk-1.5'
    portable['network']['device'] = 'auto'
    torch.save({'config': portable, 'student': student.state_dict(), 'env_steps': steps, 'grad_steps': updates,
                'track_steps': track_steps, 'teacher': str(teacher)}, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--teacher', type=Path, required=True, help='A BTR policy trained on the geometry state')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--steps', type=int, help='Decisions; default: distill.budget')
    parser.add_argument('--tracks', nargs='+',
                        help="These tracks instead of the config's split: a quick check, not a result of the method")
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Continue from the student saved in --output')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.tracks:
        config['source']['train_tracks'] = args.tracks
    if args.seed is not None:
        config['seed'] = args.seed
    cfg, source = config['distill'], config['source']
    budget = args.steps or cfg['budget']
    device = config['network']['device']
    # The folder may exist already (tools/run/night_run.sh keeps the log in it); a run in it is only continued.
    if (args.output / 'student.pt').exists() and not args.resume:
        parser.error(f'{args.output} already holds a run; pass --resume to continue it')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    generator = torch.Generator(device=device).manual_seed(config['seed'])

    saved_teacher = torch.load(args.teacher, map_location='cpu', weights_only=True)
    teacher = PolicyOnly(configure(saved_teacher['config'], device), saved_teacher['online'])
    student = StudentNet(config).to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=cfg['learning_rate'])
    augmentations = Augmentations(cfg.get('augment', []), np.random.default_rng(config['seed']), source['height'],
                                  source['width'], device)
    frame_shape = (3, source['height'], source['width'])
    labelled = LabelledFrames(cfg['capacity'], frame_shape, source['history'], len(source['steering']))
    track_steps = {track: 0 for track in source['train_tracks']}
    steps = updates = 0
    if args.resume:
        saved = torch.load(args.output / 'student.pt', map_location=device, weights_only=True)
        student.load_state_dict(saved['student'])
        steps, updates, track_steps = saved['env_steps'], saved['grad_steps'], saved['track_steps']
        trim_episode_log(args.output / 'episodes.jsonl', steps)
        if (args.output / 'current_track').exists():
            # Third-party tracks can crash the simulator; the one the run died on is left out from here on.
            del track_steps[(args.output / 'current_track').read_text()]
        print(f'Resumed at {steps} decisions with {len(track_steps)} tracks', flush=True)
    actor = StudentPolicy(config, student.state_dict())
    env = SourceEnv(source)

    def reset():
        track = min(track_steps, key=track_steps.get)
        (args.output / 'current_track').write_text(track)
        for _ in range(PLACEMENT_DRAWS):
            try:
                return env.reset(seed=int(rng.integers(2 ** 31)),
                                 options={'track': track, 'start_fraction': float(rng.random())})
            except PlacementError:
                continue
        # With the contract's karts some never reach a track's start line; ending here has tools/run/night_run.sh
        # resume the run without this track, as kartbridge.rl.train does.
        raise RuntimeError(f'{track}: no placed start in {PLACEMENT_DRAWS} draws')

    metrics, burst_left, burst_action = {}, 0, 0
    try:
        observation, info = reset()
        starts_episode = True
        with (args.output / 'episodes.jsonl').open('a') as episodes:
            while steps < budget:
                teacher_q = teacher.q_values(geometry_state(env, info))[0]
                target = torch.softmax(torch.as_tensor(teacher_q) / cfg['temperature'], 0).numpy()
                labelled.add(observation[-3:], starts_episode, target, road_ahead(env, info), info['track'])
                starts_episode = False
                # The teacher drives at first, then hands over; short random bursts widen the states that are seen.
                teacher_share = max(0., 1. - steps / cfg['handover_steps'])
                if burst_left == 0 and rng.random() < cfg['burst_chance']:
                    burst_left, burst_action = int(rng.integers(2, 6)), int(rng.integers(len(source['steering'])))
                if burst_left > 0:
                    action, burst_left = burst_action, burst_left - 1
                elif rng.random() < teacher_share:
                    action = int(teacher_q.argmax())
                else:
                    action = actor.action(observation)
                observation, _, terminated, truncated, info = env.step(action)
                steps += 1
                track_steps[info['track']] += 1
                if labelled.count >= cfg['learning_starts'] and steps % cfg['update_every'] == 0:
                    metrics = update(student, optimizer, labelled, cfg, rng, generator, augmentations, device)
                    updates += 1
                    if steps % cfg['sync_every'] == 0:
                        actor.network.load_state_dict(student.state_dict())
                if terminated or truncated:
                    episodes.write(json.dumps({'env_steps': steps, 'track': info['track'],
                                               'kart': info['kart'], 'action_delay': info['action_delay'],
                                               'opponents': info['opponents'], 'teacher_share': teacher_share,
                                               'highest_progress': info['highest_progress'],
                                               'end_reason': info['end_reason']}) + '\n')
                    episodes.flush()
                    observation, info = reset()
                    starts_episode = True
                if steps % 1000 == 0:
                    print(json.dumps({'env_steps': steps, 'teacher_share': round(teacher_share, 3), **metrics}),
                          flush=True)
                if steps % cfg['checkpoint_every'] == 0:
                    save_student(args.output / 'student.pt', config, student, steps, updates, track_steps,
                                 args.teacher)
    except KeyboardInterrupt:
        print('Interrupted; saving the current student.', flush=True)
    finally:
        save_student(args.output / 'student.pt', config, student, steps, updates, track_steps, args.teacher)
        env.close()
    (args.output / 'current_track').unlink()
    print(f'Checkpoint: {args.output / "student.pt"}; decisions={steps}', flush=True)


if __name__ == '__main__':
    main()
