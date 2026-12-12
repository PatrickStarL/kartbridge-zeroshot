"""Score the frame-reading parts of the pipeline offline under one change that another game would bring.

Another game changes many things at once. This changes one at a time on frames of the unseen tracks with known
labels. The change is either in the log itself (collected with other karts, delays or opponents) or an edit of its
frames: a camera stand-in (zoom, the image moved up or down) or an overlay (a block HUD, or the HUD and the vehicle cut
from a Mario Kart Wii frame, which training never draws). For each edit it reports

- the road the road models read: the lateral error at each lookahead, and how long the read road is against the true
  one (its scale);
- what the teacher's steering on that road costs: the regret under the teacher's Q on the true road and the true
  speed (as kartbridge.eval.offline_regret), with the teacher's speed given as the constant 14 m/s, as the speed a
  learned odometry reads from the same frames, and as the true speed;
- with --odometry, the odometry's errors and the scale of the motion and the speed it reads;
- when the log holds several karts, the speed and the regrets per kart.

The logs need the pose that kartbridge.data.collect records. The edits stand in for another game; they are not one.

uv run python -m kartbridge.eval.standins --edits unchanged "mkw: 8 rows up, vehicle, hud" \
    --road-models checkpoints/road_varied253_dinov2_seed83{1,2,3,4}.pt --mirror \
    --odometry checkpoints/odometry_pose253_shift_seed831.pt --output runs/studies/standins/varied.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional

from ..contract import ROOT, load, tracks as split_tracks
from ..data.logs import shrink_observation, stacked_observations
from ..env.geometry import LOOKAHEADS
from ..models.odometry import load_odometry, motion_labels, score
from ..pipeline.reader import RoadReader
from ..rl.learner import PolicyOnly
from ..runtime import configure
from .offline_regret import choice_scores, teacher_q

# The constant the pipeline has given the teacher as its speed so far, in m/s.
FIXED_SPEED = 14.
# The edits are written in the pixels of a 140x75 frame and scaled to the frames they edit, so that a model reading
# 280x150 frames meets the same change of the image as one reading 140x75 frames.
BASE_HEIGHT, BASE_WIDTH = 75, 140


def rows_at(frames, rows):
    """`rows` of a 140x75 frame, in rows of these frames."""
    return round(rows * frames.shape[-2] / BASE_HEIGHT)
# The overlay of a console kart racer on a 140x75 frame, as (top, bottom, left, right) in pixels and an RGB colour:
# an item box top left, a timer top right, a minimap with a track outline on the right, the rank bottom left.
# Together about a seventh of the image. STK renders its frames without any overlay.
HUD_BLOCKS = (
    ((4, 20, 4, 22), (40, 40, 40)), ((6, 18, 6, 20), (230, 230, 230)),
    ((4, 10, 100, 136), (240, 240, 240)),
    ((28, 62, 114, 136), (30, 30, 60)), ((33, 57, 118, 132), (220, 220, 230)), ((35, 55, 120, 130), (30, 30, 60)),
    ((54, 70, 4, 18), (250, 200, 30)),
)


def hud(frames):
    """Paint HUD_BLOCKS over every frame of the stacks."""
    batch, channels, height, width = frames.shape
    images = frames.float().reshape(batch, channels // 3, 3, height, width).clone()
    across, down = width / BASE_WIDTH, height / BASE_HEIGHT
    for (top, bottom, left, right), color in HUD_BLOCKS:
        top, bottom, left, right = round(top * down), round(bottom * down), round(left * across), round(right * across)
        images[:, :, :, top:bottom, left:right] = torch.tensor(color, dtype=torch.float32).reshape(3, 1, 1)
    return images.reshape(frames.shape)


# Overlays cut from one Mario Kart Wii frame at 140x75: its HUD (timer, lap count, rank, the minimap's curve and icons)
# and its bike and rider, each an RGBA image whose opaque pixels are the overlay. Training never draws these; its
# overlays are kartbridge.data.augment's console_hud_drawing and vehicle_drawing, drawn at random.
MKW_OVERLAYS = Path(__file__).resolve().parent / 'overlays'


def zoom(frames, factor):
    """Keep the central 1/factor of the image and stretch it back: a narrower field of view."""
    height, width = frames.shape[-2:]
    crop_height, crop_width = round(height / factor), round(width / factor)
    top, left = (height - crop_height) // 2, (width - crop_width) // 2
    crop = frames[:, :, top:top + crop_height, left:left + crop_width].float()
    return functional.interpolate(crop, size=(height, width), mode='bilinear', align_corners=False)


def shift_down(frames, rows):
    """Move the image down by `rows` (up when negative), repeating the edge row: a camera pitched up or down."""
    height = frames.shape[-2]
    index = (torch.arange(height, device=frames.device) - rows).clamp(0, height - 1)
    return frames[:, :, index].float()


def mkw_overlay(frames, names):
    """Paint the named overlays of MKW_OVERLAYS, in order, over every frame of the stacks."""
    batch, channels, height, width = frames.shape
    images = frames.float().reshape(batch, channels // 3, 3, height, width)
    for name in names:
        overlay = np.asarray(Image.open(MKW_OVERLAYS / f'{name}.png'))
        # Cut at 140x75: scaled to the frames by nearest neighbour.
        rows = np.arange(height) * overlay.shape[0] // height
        columns = np.arange(width) * overlay.shape[1] // width
        overlay = overlay[rows][:, columns]
        opaque = torch.as_tensor(overlay[..., 3] > 0, device=frames.device)
        colour = torch.as_tensor(overlay[..., :3].transpose(2, 0, 1).copy(), device=frames.device).float()
        images = torch.where(opaque, colour, images)
    return images.reshape(frames.shape)


EDITS = {
    'unchanged': lambda frames: frames.float(),
    'zoom 1.25': lambda frames: zoom(frames, 1.25),
    'image 8 rows down': lambda frames: shift_down(frames, rows_at(frames, 8)),
    'image 8 rows up': lambda frames: shift_down(frames, rows_at(frames, -8)),
    # Beyond what the contract's shift_zoom moves the image by in training (25%, 11% of the height).
    'zoom 1.5': lambda frames: zoom(frames, 1.5),
    'image 12 rows down': lambda frames: shift_down(frames, rows_at(frames, 12)),
    'hud': hud,
    # The three changes of the image at once, for a score with everything changed.
    'zoom 1.25, 8 rows down, hud': lambda frames: hud(shift_down(zoom(frames, 1.25), rows_at(frames, 8))),
    'mkw hud': lambda frames: mkw_overlay(frames, ['mkw_hud']),
    'mkw vehicle': lambda frames: mkw_overlay(frames, ['mkw_vehicle']),
    # The MKW frame's horizon lies about 8 rows above STK's at this resolution; the overlays do not move with it.
    'mkw: 8 rows up, vehicle, hud': lambda frames: mkw_overlay(shift_down(frames, rows_at(frames, -8)),
                                                             ['mkw_vehicle', 'mkw_hud']),
}


def read_track(name, data, edit, reader, odometry, history, device):
    """One log under one edit: the read road, and the true and the read motion of every row."""
    frames = torch.as_tensor(stacked_observations(data, history))
    edited = edit(frames).round().clamp(0, 255).to(torch.uint8)
    points = np.stack([reader.points(observation) for observation in edited.numpy()])
    motion, valid = motion_labels(data)
    track = {'truth': data['points'], 'read': points, 'motion': motion, 'valid': valid,
             'on_road': data['on_road'].astype(bool), 'kart': data['kart'], 'track': np.full(len(points), name)}
    if odometry is not None:
        # An odometry trained on smaller frames reads them shrunk to its size, as SourceEnv shrinks its render.
        seen = edited
        if seen.shape[-1] != odometry.frame_size[0]:
            seen = torch.as_tensor(np.stack([shrink_observation(stack, *odometry.frame_size) for stack in seen.numpy()]))
        track['read_motion'] = np.concatenate([odometry.motion(seen[start:start + 256].to(device))
                                               for start in range(0, len(seen), 256)])
    return track


def regrets(teacher, truth, read, speeds, true_speed):
    """The regret of the teacher's choice on the true and on the read road, for each way of giving it its speed."""
    q = teacher_q(teacher, truth, true_speed)
    result = {}
    for name, speed in speeds.items():
        result[f'true road, {name}'] = choice_scores(q, teacher_q(teacher, truth, speed).argmax(1))['regret']
        result[f'read road, {name}'] = choice_scores(q, teacher_q(teacher, read, speed).argmax(1))['regret']
    return result


def summarize(tracks, teacher):
    """The scores of one edit over all its tracks."""
    joined = {key: np.concatenate([track[key] for track in tracks]) for key in tracks[0]}
    truth, read, motion = joined['truth'], joined['read'], joined['motion']
    # Rows with a motion from the row before (so with a true speed), on the road, with a finite true road.
    rows = np.flatnonzero(joined['valid'] & joined['on_road'] & np.isfinite(truth).all((1, 2)))
    true_speed = motion[rows, 3]
    speeds = {'14 m/s': np.full(len(rows), FIXED_SPEED), 'true speed': true_speed}
    summary = {'frames': int(len(rows)),
               'read_lateral_mae_m': np.abs(read[rows, :, 0] - truth[rows, :, 0]).mean(0).round(3).tolist(),
               # Above 1: the road is read longer than it is, as through a camera that makes things look further away.
               'read_forward_scale': (read[rows, :, 1].mean(0) / truth[rows, :, 1].mean(0)).round(3).tolist()}
    if 'read_motion' in joined:
        read_motion = joined['read_motion']
        speeds['odometry speed'] = read_motion[rows, 3]
        summary['odometry'] = score(read_motion, motion, joined['valid'])
        summary['odometry']['forward_scale'] = float(read_motion[rows, 0].sum() / motion[rows, 0].sum())
        summary['odometry']['speed_scale'] = float(read_motion[rows, 3].mean() / true_speed.mean())
    summary['regret'] = regrets(teacher, truth[rows], read[rows], speeds, true_speed)

    karts = sorted(set(joined['kart'][rows].tolist()))
    if len(karts) > 1:
        summary['karts'] = {}
        for kart in karts:
            mine = joined['kart'][rows] == kart
            kart_rows = rows[mine]
            kart_speeds = {name: speed[mine] for name, speed in speeds.items()}
            summary['karts'][kart] = {
                'frames': int(mine.sum()), 'true_speed_mean': float(true_speed[mine].mean()),
                'regret': regrets(teacher, truth[kart_rows], read[kart_rows], kart_speeds, true_speed[mine])}
            if 'read_motion' in joined:
                read_speed = joined['read_motion'][kart_rows, 3]
                summary['karts'][kart]['read_speed_mean'] = float(read_speed.mean())
                summary['karts'][kart]['speed_mae'] = float(np.abs(read_speed - true_speed[mine]).mean())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data', type=Path, default=ROOT / load('dataset')['root'] / 'rule',
                        help="A folder of logs with the pose; default: the rule's frames of the contract")
    parser.add_argument('--tracks', nargs='+', help='Default: the 30 unseen tracks')
    parser.add_argument('--edits', nargs='+', choices=list(EDITS), default=['unchanged'])
    parser.add_argument('--road-models', type=Path, nargs='+', required=True)
    parser.add_argument('--mirror', action='store_true', help='Read each frame and its mirror image')
    parser.add_argument('--teacher', type=Path, default=ROOT / 'checkpoints/btr_geometry_teacher_seed831_600k.pt')
    parser.add_argument('--odometry', type=Path, help='A learned odometry: the speed and the motion it reads')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reader = RoadReader(args.road_models, args.mirror)
    device = reader.config['network']['device']
    history = reader.config['source']['history']
    saved_teacher = torch.load(args.teacher, map_location='cpu', weights_only=True)
    teacher = PolicyOnly(configure(saved_teacher['config'], device), saved_teacher['online'])
    odometry = None if args.odometry is None else load_odometry(args.odometry, device)
    tracks = args.tracks or split_tracks('unseen')

    report = {'data': str(args.data), 'tracks': tracks, 'lookaheads_m': list(LOOKAHEADS),
              'road_models': [path.name for path in args.road_models], 'mirror': args.mirror,
              'teacher': args.teacher.name, 'odometry': None if args.odometry is None else args.odometry.name,
              'edits': {}}
    for name in args.edits:
        read = [read_track(track, np.load(args.data / f'{track}.npz'), EDITS[name], reader, odometry, history, device)
                for track in tracks]
        summary = report['edits'][name] = summarize(read, teacher)
        line = (f"{name}: {summary['frames']} frames, lateral error at 10/20/30 m "
                f"{summary['read_lateral_mae_m'][1]:.2f}/{summary['read_lateral_mae_m'][3]:.2f}/"
                f"{summary['read_lateral_mae_m'][4]:.2f} m, read road scale at 30 m "
                f"{summary['read_forward_scale'][4]:.2f}; regret on the read road "
                + ', '.join(f"{key.split(', ')[1]} {value:.3f}" for key, value in summary['regret'].items()
                            if key.startswith('read road')))
        if odometry is not None:
            line += (f"; odometry speed error {summary['odometry']['speed_m_per_s_mae']:.2f} m/s, speed scale "
                     f"{summary['odometry']['speed_scale']:.2f}, motion scale {summary['odometry']['forward_scale']:.2f}")
        print(line, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
