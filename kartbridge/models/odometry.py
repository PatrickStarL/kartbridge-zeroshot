"""Learn the kart's motion between two decisions from its frames: a learned odometry, scored offline.

The motion from one decision to the next is given in the kart's frame at the first of them: metres forward, metres to
the right, the turn of the heading in radians (positive to the right), and the speed at the second one. The labels
come from the pose the contract's logs record (privileged, so labels only); the network reads the stack of four
frames and nothing else, so that it can run where the game gives no pose. It is the trunk of the road model with its
own head. The pipeline gives the teacher the speed it reads (experiments/main_method/README.md).

uv run python -m kartbridge.models.odometry --output runs/odometry/seed831.pt     # checkpoints/odometry_pose253_seed831.pt
uv run python -m kartbridge.models.odometry --shift --output runs/odometry/shift_seed831.pt   # for another camera
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..contract import log_path, tracks as split_tracks
from ..data.augment import color_mix, shift_and_zoom
from ..data.logs import Stacks, split, stack_rows
from ..runtime import configure, load_config
from .network import ImpalaCNNBlock

# Units of the four outputs, so that each is of order one: forward m, right m, turn rad, speed m/s.
MOTION_SCALE = torch.tensor([1.5, 0.3, 0.15, 20.])
BATCH_SIZE = 64
# A step longer than this is a teleport of the game, not a motion; such rows are left out.
MAX_STEP_M = 5.
# Decisions over which the integrated motion is scored: about 2 s, the time to drive the 30 m a road model reads.
WINDOW = 20


def heading(front, position):
    """Unit heading in the ground plane (x, z) from the front point and the position of the kart."""
    direction = (front - position)[..., [0, 2]]
    return direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def yaw(direction):
    """The angle of a heading; it grows when the kart turns to its right."""
    return np.arctan2(direction[..., 0], direction[..., 1])


def motion_labels(data):
    """Per row: the motion from the previous row to this one, and whether there is one (same episode, no teleport)."""
    position = data['position'].astype(np.float64)
    direction = heading(data['front'].astype(np.float64), position)
    offset = position[1:][:, [0, 2]] - position[:-1][:, [0, 2]]
    before = direction[:-1]
    forward = (offset * before).sum(1)
    # As geometry.to_kart_frame: positive to the kart's right.
    right = offset[:, 0] * before[:, 1] - offset[:, 1] * before[:, 0]
    turn = np.angle(np.exp(1j * (yaw(direction[1:]) - yaw(before))))
    labels = np.zeros((len(position), 4), dtype=np.float32)
    labels[1:] = np.stack([forward, right, turn, data['speed'][1:]], axis=1)
    valid = np.zeros(len(position), dtype=bool)
    valid[1:] = (data['episode'][1:] == data['episode'][:-1]) & (np.hypot(forward, right) < MAX_STEP_M)
    return labels, valid & np.isfinite(labels).all(1)


def load_motion(paths, history):
    """Frames read as stacks, motion labels, which rows have one, and the rows of every track; `paths` maps a track
    to its log."""
    tracks = list(paths)
    files = [np.load(paths[track]) for track in tracks]
    counts = [len(data['episode']) for data in files]
    frames = torch.empty((sum(counts), 3, *files[0]['frame'].shape[-2:]), dtype=torch.uint8)
    labels, valid, source, rows = [], [], [], {}
    start = 0
    for track, data, count in zip(tracks, files, counts):
        rows[track] = slice(start, start + count)
        frames[rows[track]] = torch.as_tensor(data['frame'])
        source.append(torch.as_tensor(stack_rows(data['episode'], history)) + start)
        track_labels, track_valid = motion_labels(data)
        labels.append(torch.as_tensor(track_labels))
        valid.append(torch.as_tensor(track_valid))
        start += count
    return Stacks(frames, torch.cat(source)), torch.cat(labels), torch.cat(valid), rows


class OdometryNet(nn.Module):
    """The road model's convolutional trunk over the stack of frames, and a head with the four motion outputs."""

    def __init__(self, config, in_channels):
        super().__init__()
        network = config['network']
        size = network['model_size']
        norm = torch.nn.utils.parametrizations.spectral_norm
        depths = [in_channels, 16 * size, 32 * size, 32 * size]
        self.conv = nn.Sequential(*(ImpalaCNNBlock(depths[i], depths[i + 1], norm_func=norm) for i in range(3)),
                                  nn.AdaptiveMaxPool2d((6, 6)), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32 * size * 6 * 6, network['linear_size']), nn.ReLU(),
                                  nn.Linear(network['linear_size'], 4))
        self.register_buffer('motion_scale', MOTION_SCALE.clone())

    def forward(self, observation):
        """Scaled outputs; multiply by motion_scale for metres, radians and m/s."""
        return self.head(self.conv(observation.float() / 255).flatten(1))

    @torch.inference_mode()
    def motion(self, observation):
        return (self(observation) * self.motion_scale).cpu().numpy()


def load_odometry(path, device):
    """A saved odometry on `device`, ready to read the motion from stacks of frames."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    config = configure(saved['config'], device)
    network = OdometryNet(config, 3 * config['source']['history']).to(device)
    network.load_state_dict(saved['odometry'])
    # The (width, height) of the frames it was trained on, for readers of larger frames to shrink theirs to.
    network.frame_size = (config['source']['width'], config['source']['height'])
    return network.eval()


def mirror_motion(frames, labels, generator):
    """Flip half of the samples left to right: the motion to the right and the turn change sign with them."""
    flip = torch.rand(frames.shape[0], generator=generator, device=frames.device) < 0.5
    frames = torch.where(flip[:, None, None, None], frames.flip(-1), frames)
    sign = torch.where(flip, -1., 1.)
    ones = torch.ones_like(sign)
    return frames, labels * torch.stack([ones, sign, sign, ones], dim=1)


def fit(config, frames, labels, index, epochs, seed, shift=False):
    device = config['network']['device']
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    network = OdometryNet(config, frames.shape[1]).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-4)
    scale = MOTION_SCALE.to(device)
    grad_steps = 0
    for epoch in range(epochs):
        network.train()
        order = index[torch.randperm(len(index))]
        losses = []
        for start in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            batch_frames, targets = mirror_motion(frames[batch].to(device), labels[batch].to(device), generator)
            if shift:
                # The motion in metres stays the label, as the road does for a road model trained this way.
                batch_frames = shift_and_zoom(batch_frames, generator)
            batch_frames = color_mix(batch_frames, generator)
            loss = nn.functional.smooth_l1_loss(network(batch_frames), targets / scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            grad_steps += 1
        print(f'epoch {epoch + 1}: loss {np.mean(losses):.4f}', flush=True)
    return network, grad_steps


def predict(network, frames, rows, device):
    network.eval()
    outputs = []
    for start in range(rows.start, rows.stop, 256):
        outputs.append(network.motion(frames[slice(start, min(start + 256, rows.stop))].to(device)))
    return np.concatenate(outputs)


def integrate(steps):
    """The pose after a run of motions, in the frame of the first: (forward m, right m, heading rad)."""
    x = y = angle = 0.
    for forward, right, turn in steps:
        x += forward * np.cos(angle) - right * np.sin(angle)
        y += forward * np.sin(angle) + right * np.cos(angle)
        angle += turn
    return np.array([x, y, angle])


def score(predicted, labels, valid):
    """Per-step errors and R², and the drift of the pose integrated over WINDOW decisions, on one group of rows."""
    rows = np.flatnonzero(valid)
    error = predicted[rows] - labels[rows]
    result = {'steps': int(len(rows))}
    for column, name in enumerate(('forward_m', 'right_m', 'turn_rad', 'speed_m_per_s')):
        truth = labels[rows, column]
        result[f'{name}_mae'] = float(np.abs(error[:, column]).mean())
        result[f'{name}_r2'] = float(1 - (error[:, column] ** 2).sum() / ((truth - truth.mean()) ** 2).sum())
    position_errors, heading_errors, distances = [], [], []
    for start in range(len(valid) - WINDOW):
        window = slice(start + 1, start + 1 + WINDOW)
        if not valid[window].all():
            continue
        true_pose = integrate(labels[window, :3])
        read_pose = integrate(predicted[window, :3])
        position_errors.append(np.hypot(*(read_pose[:2] - true_pose[:2])))
        heading_errors.append(abs(np.angle(np.exp(1j * (read_pose[2] - true_pose[2])))))
        distances.append(np.hypot(*true_pose[:2]))
    if position_errors:
        result.update({'windows': len(position_errors), 'window_decisions': WINDOW,
                       'window_mean_distance_m': float(np.mean(distances)),
                       'window_position_error_m': float(np.mean(position_errors)),
                       'window_position_error_median_m': float(np.median(position_errors)),
                       'window_heading_error_deg': float(np.degrees(np.mean(heading_errors)))})
    return result


def score_tracks(network, frames, labels, valid, rows, tracks, device):
    """The scores of a group of tracks, from each track's predictions joined end to end."""
    predicted, truth, flags = [], [], []
    for track in tracks:
        predicted.append(predict(network, frames, rows[track], device))
        truth.append(labels[rows[track]].numpy())
        # The first row of every track has no motion; it also keeps windows from running across two tracks.
        track_valid = valid[rows[track]].numpy().copy()
        track_valid[0] = False
        flags.append(track_valid)
    return score(np.concatenate(predicted), np.concatenate(truth), np.concatenate(flags))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--kind', default='karts', help="The contract's kind of frames of the train split to train on")
    parser.add_argument('--test-kind', default='rule', help='The kind of frames of the unseen tracks to score on')
    parser.add_argument('--root', type=Path, help="The folder of the contract's logs; default: the dataset's root")
    parser.add_argument('--tracks', nargs='+', help='Train on these tracks instead of the train split: a quick check')
    parser.add_argument('--test-tracks', nargs='+', help='Score on these tracks instead of the unseen ones')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=831)
    parser.add_argument('--shift', action='store_true',
                        help='Also move the frames up or down and zoom in at random while training, so that the '
                             'metres it reads depend less on where the camera is')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = load_config()
    device = config['network']['device']
    history = config['source']['history']
    tracks = args.tracks or split_tracks('train')
    frames, labels, valid, rows = load_motion({track: log_path(args.kind, track, args.root) for track in tracks},
                                              history)
    train_rows, validation_rows = zip(*(split(rows[track]) for track in tracks))
    index = torch.cat([torch.arange(part.start, part.stop) for part in train_rows])
    index = index[valid[index]]
    network, grad_steps = fit(config, frames, labels, index, args.epochs, args.seed, args.shift)

    # Validation: the last frames of every training track, which training never saw.
    validation_valid = torch.zeros_like(valid)
    for part in validation_rows:
        validation_valid[part] = valid[part]
    report = {'kind': args.kind, 'tracks': len(tracks), 'train_steps': int(len(index)), 'epochs': args.epochs,
              'seed': args.seed, 'shift': args.shift,
              'validation': score_tracks(network, frames, labels, validation_valid, rows, tracks, device)}
    test_tracks = args.test_tracks or split_tracks('unseen')
    test_paths = {track: log_path(args.test_kind, track, args.root) for track in test_tracks}
    test_frames, test_labels, test_valid, test_rows = load_motion(test_paths, history)
    report['test'] = score_tracks(network, test_frames, test_labels, test_valid, test_rows, test_tracks, device)
    report['test_kind'] = args.test_kind

    portable = deepcopy(config)
    portable['source']['asset_root'] = 'assets/stk-1.5'
    portable['network']['device'] = 'auto'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'config': portable, 'odometry': network.state_dict(), 'env_steps': int(len(index)),
                'grad_steps': grad_steps}, args.output)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
