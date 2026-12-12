"""Train a road model (frames -> the road ahead) on the contract's logs from a recipe, and score it offline.

A recipe (configs/road_*.yaml) names the kinds of frames and the splits it trains on, the augmentations it uses, the
encoder (BTR's convolutional trunk trained from scratch, or a frozen DINOv2 ViT-S/14) and the epochs. The checkpoint
keeps the recipe beside the weights.

uv run python -m kartbridge.models.road_model --recipe configs/road_baseline.yaml --seed 831 \
    --output runs/road_models/baseline/seed831.pt
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize
import yaml

from ..contract import load, log_path, tracks
from ..data.augment import Augmentations, mirror
from ..data.logs import load_logs, split
from ..env.geometry import AIM_INDEX, LOOKAHEADS, POINT_SCALE, steering_action
from ..runtime import load_config
from . import bridges
from .derived import build as build_derived
from .network import ImpalaCNNBlock

BATCH_SIZE = 64


def road_head(network):
    """Encoder features -> the road points ahead; `network` is the network section of a config."""
    return nn.Sequential(
        nn.Linear(32 * network['model_size'] * 6 * 6, network['linear_size']), nn.ReLU(),
        nn.Linear(network['linear_size'], 2 * len(LOOKAHEADS)))


class DinoFrames(nn.Module):
    """Each frame of the stack through a frozen DINOv2 ViT-S/14, its patch tokens laid out as a feature map; the
    frames' maps side by side in the channels. Frames are scaled up to a multiple of the 14-pixel patch."""

    def __init__(self, frames):
        super().__init__()
        self.frames = frames
        # From torch.hub's cache after the first download (github.com/facebookresearch/dinov2).
        self.model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14', trust_repo=True)
        self.model.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    def per_frame(self, images):
        """(n, 3, H, W) single frames in [0, 1] -> (n, 384, rows, columns) patch features."""
        height, width = images.shape[-2:]
        size = (-(-height // 14) * 14, -(-width // 14) * 14)
        images = nn.functional.interpolate(images, size=size, mode='bilinear', align_corners=False)
        images = (images - self.mean) / self.std
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=images.is_cuda):
            tokens = self.model.forward_features(images)['x_norm_patchtokens']
        rows, columns = size[0] // 14, size[1] // 14
        return tokens.float().reshape(-1, rows, columns, tokens.shape[-1]).permute(0, 3, 1, 2)

    def forward(self, frames):
        batch, _, height, width = frames.shape
        maps = self.per_frame(frames.reshape(batch * self.frames, 3, height, width))
        return maps.reshape(batch, -1, *maps.shape[-2:])


class RoadNet(nn.Module):
    """The convolutional trunk of the BTR network, or a frozen DINOv2, with a regression head.

    With network.encoder 'dinov2_vits14' the frozen DINOv2 reads every frame, and a 1x1 convolution brings its
    features to the width of the trunk it replaces. With network.input_scale above 1 the frames are scaled up
    smoothly first, so that DINOv2 reading 140x75 frames gets the 11x20 patch grid it has on 280x150 frames.
    """

    def __init__(self, config, in_channels):
        super().__init__()
        network = config['network']
        # Checkpoints of the exploration branch may carry these keys; only their defaults are read here.
        if network.get('keypoints') or network.get('paths') or network.get('pool', 'max') != 'max':
            raise ValueError('this road model uses keypoints, paths or attention pooling, which are not kept here')
        self.input_scale = network.get('input_scale', 1.0)
        if config['source'].get('derived') and network.get('encoder') == 'dinov2_vits14':
            raise ValueError('a derived channel is read by the convolutional trunk, not by a frozen DINOv2')
        norm = torch.nn.utils.parametrizations.spectral_norm
        size = network['model_size']
        depths = [in_channels, 16 * size, 32 * size, 32 * size]
        pool = nn.AdaptiveMaxPool2d((6, 6))
        if network.get('encoder') == 'dinov2_vits14':
            # The first three modules give the feature map, as the three Impala blocks do.
            self.conv = nn.Sequential(
                DinoFrames(in_channels // 3), nn.Conv2d(in_channels // 3 * 384, 32 * size, 1), nn.ReLU(),
                pool, nn.ReLU())
        elif network.get('encoder') in bridges.ENCODERS:
            # Estimated depth, alone or beside DINOv2 (kartbridge/models/bridges.py): they read the RGB stack in the
            # closed loop and the depth computed beforehand in training, so the frame count comes from the config.
            self.conv = bridges.encoder_modules(network['encoder'], config['source']['history'], size, pool)
        else:
            self.conv = nn.Sequential(
                *(ImpalaCNNBlock(depths[i], depths[i + 1], norm_func=norm) for i in range(3)),
                pool, nn.ReLU())
        self.head = road_head(network)

    def scale(self, frames):
        """Frames in [0, 1] scaled by network.input_scale; each frame on its own, so a stack or one frame alike."""
        if self.input_scale < 1.0:
            return nn.functional.interpolate(frames, scale_factor=self.input_scale, mode='area')
        if self.input_scale > 1.0:
            return nn.functional.interpolate(frames, scale_factor=self.input_scale, mode='bilinear',
                                             align_corners=False)
        return frames

    def forward(self, observation):
        frames = self.scale(observation.float() / 255)
        features = self.conv(frames).flatten(1)
        return self.head(features).reshape(-1, len(LOOKAHEADS), 2)


class RoadPolicy:
    """Frames -> predicted road ahead -> pure pursuit toward the predicted aim point."""

    def __init__(self, config, weights):
        self.steering = config['source']['steering']
        self.device = config['network']['device']
        self.derived = build_derived(config['source'].get('derived'), self.device)
        channels = 3 * config['source']['history']
        if self.derived is not None:
            channels = self.derived.width(channels)
        self.network = RoadNet(config, channels).to(self.device)
        load_weights(self.network, weights)
        self.network.eval()
        # Only used for inference: spectral normalization's weights are computed once here instead of at every call.
        for module in list(self.network.modules()):
            if parametrize.is_parametrized(module, 'weight'):
                parametrize.remove_parametrizations(module, 'weight', leave_parametrized=True)

    @torch.inference_mode()
    def output(self, observation):
        """The network's output for one observation or a batch."""
        tensor = torch.as_tensor(observation, device=self.device)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if self.derived is not None:
            tensor = self.derived(tensor)
        return self.network(tensor).cpu().numpy()

    def points(self, observation):
        return self.output(observation) * POINT_SCALE

    def action(self, observation):
        return steering_action(self.points(observation)[0, AIM_INDEX], self.steering)


def errors(predicted, truth, steering):
    lateral_error = np.abs(predicted[:, :, 0] - truth[:, :, 0])
    predicted_actions = np.array([steering_action(aim, steering) for aim in predicted[:, AIM_INDEX]])
    true_actions = np.array([steering_action(aim, steering) for aim in truth[:, AIM_INDEX]])
    return {
        'frames': len(truth),
        'aim_lateral_mae_m': float(lateral_error[:, AIM_INDEX].mean()),
        'aim_lateral_median_m': float(np.median(lateral_error[:, AIM_INDEX])),
        # The error of always predicting a straight road, for scale.
        'aim_lateral_mae_if_straight_m': float(np.abs(truth[:, AIM_INDEX, 0]).mean()),
        'same_action': float((predicted_actions == true_actions).mean()),
        'action_within_one_level': float((np.abs(predicted_actions - true_actions) <= 1).mean()),
    }


@torch.inference_mode()
def score(network, frames, points, on_road, rows, steering, device, batch_size=256, derived=None, folds=None):
    """Lateral error of the predicted aim point and agreement of the resulting steering action, on the given rows.
    `folds` (per frame row) gives a cross-fitted derived channel the fold model of each row."""
    network.eval()
    rows = torch.arange(len(frames))[rows]

    def read(chunk):
        batch = frames[chunk].to(device)
        if derived is None:
            return batch
        return derived(batch, None if folds is None else folds[chunk].to(device))

    predicted = torch.cat([network(read(rows[i:i + batch_size])) for i in range(0, len(rows), batch_size)])
    predicted = (predicted * POINT_SCALE).cpu().numpy()
    truth = points[rows].numpy()
    keep = on_road[rows].numpy()
    return {'all_frames': errors(predicted, truth, steering),
            'on_road_frames': errors(predicted[keep], truth[keep], steering)}


def fit(config, frames, points, train_rows, augment, epochs, seed, derived=None, folds=None):
    """Train a road model on the given rows with the contract's augmentations named in `augment`. `folds` (per frame
    row) gives a cross-fitted derived channel the fold model that never saw the row's track."""
    device = config['network']['device']
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    # The overlays are drawn once, shape by shape on the CPU, from their own generator.
    rng = np.random.default_rng(seed)
    height, width = frames.shape[-2:]
    if config['network'].get('encoder') in bridges.ENCODERS:
        augmentations = bridges.DepthAugmentations(
            augment, rng, height, width, device, bridges.channels_per_frame(config['network']['encoder']),
            config['source']['history'])
    else:
        augmentations = Augmentations(augment, rng, height, width, device)
    channels = frames.shape[1] if derived is None else derived.width(frames.shape[1])
    network = RoadNet(config, channels).to(device)
    optimizer = torch.optim.Adam([weight for weight in network.parameters() if weight.requires_grad], lr=3e-4)
    index = torch.cat([torch.arange(rows.start, rows.stop) for rows in train_rows])
    # About one frame in 80,000 on the add-on tracks has a label that is not finite, and one such row is
    # enough to turn every weight into NaN.
    index = index[torch.isfinite(points[index]).flatten(1).all(1)]
    grad_steps = 0
    for epoch in range(epochs):
        network.train()
        order = index[torch.randperm(len(index))]
        losses = []
        for start in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            batch_frames, targets = frames[batch].to(device), points[batch].to(device)
            if augmentations.mirror:
                batch_frames, targets = mirror(batch_frames, targets, generator)
            batch_frames = augmentations(batch_frames, generator)
            if derived is not None:
                # After the augmentations: the planes are a reading of the frames the network sees.
                batch_frames = derived(batch_frames, None if folds is None else folds[batch].to(device))
            loss = nn.functional.smooth_l1_loss(network(batch_frames), targets / POINT_SCALE)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            grad_steps += 1
        print(f'epoch {epoch + 1}: loss {np.mean(losses):.4f}', flush=True)
    return network, grad_steps


FROZEN_ENCODER = 'conv.0.model.'    # the keys of the frozen DINOv2 in a RoadNet's weights


def load_weights(network, weights):
    """Load a road model's weights. A checkpoint may leave out the frozen DINOv2 (tools/setup/slim_checkpoint.py,
    90 MB down to 2 MB); the network then keeps the weights torch.hub gave it, which are the same ones."""
    result = network.load_state_dict(weights, strict=False)
    missing = [key for key in result.missing_keys if not key.startswith(FROZEN_ENCODER)]
    if missing or result.unexpected_keys:
        raise RuntimeError(f'road model weights do not fit: missing {missing}, unexpected {result.unexpected_keys}')


def save(path, config, network, recipe, train_frames, grad_steps):
    portable = deepcopy(config)
    portable['source']['asset_root'] = 'assets/stk-1.5'
    portable['network']['device'] = 'auto'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'config': portable, 'road_model': network.state_dict(), 'recipe': recipe,
                'env_steps': train_frames, 'grad_steps': grad_steps}, path)


def training_logs(recipe, root, only=None):
    """The logs a recipe trains on, by name 'kind/track': for each entry of recipe.data, every track of its split, or
    with `only` these tracks."""
    paths = {}
    for entry in recipe['data']:
        if load('dataset')['kinds'][entry['kind']].get('reference_only') and not recipe.get('reference_only'):
            raise ValueError(f"{entry['kind']} is not in the contract; only a recipe marked reference_only uses it")
        for track in only or tracks(entry['split']):
            paths[f"{entry['kind']}/{track}"] = log_path(entry['kind'], track, root)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--recipe', type=Path, required=True, help='A road model recipe, configs/road_*.yaml')
    parser.add_argument('--root', type=Path, help="The folder of the contract's logs; default: the dataset's root")
    parser.add_argument('--seed', type=int, default=831)
    parser.add_argument('--tracks', nargs='+',
                        help="Train on these tracks instead of the recipe's splits: a quick check, not a result")
    parser.add_argument('--heldout-tracks', nargs='+', help="Score on these tracks instead of the recipe's heldout")
    parser.add_argument('--epochs', type=int, help="Instead of the recipe's epochs, for a quick check")
    parser.add_argument('--output', type=Path, required=True, help='Checkpoint path; the report is written beside it')
    args = parser.parse_args()
    recipe = yaml.safe_load(args.recipe.read_text())['road_model']
    if args.tracks or args.heldout_tracks or args.epochs:
        recipe = {**recipe, 'quick_check': True, 'epochs': args.epochs or recipe['epochs']}
    config = load_config()
    config['network']['input_scale'] = recipe.get('input_scale', 1.0)
    if recipe['encoder'] == 'dinov2_vits14' or recipe['encoder'] in bridges.ENCODERS:
        config['network']['encoder'] = recipe['encoder']
    if recipe.get('derived'):
        config['source']['derived'] = recipe['derived']
    device = config['network']['device']
    derived = build_derived(recipe.get('derived'), device, cross_fit=True)
    steering = config['source']['steering']
    paths = training_logs(recipe, args.root, args.tracks)
    heldout = {f'heldout/{track}': log_path('rule', track, args.root)
               for track in args.heldout_tracks or tracks(recipe['heldout'])}
    history = config['source']['history']
    frames, points, on_road, rows = load_logs({**paths, **heldout}, history, recipe.get('frames_on_disk', False))
    if recipe['encoder'] in bridges.ENCODERS:
        # The depth of the same logs, computed beforehand (tools/run/depth_logs.py), under recipe.depth_root with
        # the contract's layout. Its labels are the logs' own; only its frames are read.
        depth_root = Path(recipe['depth_root'])
        depth_paths = {name: depth_root / Path(path).parent.name / Path(path).name
                       for name, path in {**paths, **heldout}.items()}
        depth, _, _, depth_rows = load_logs(depth_paths, history, on_disk=True)
        if any(depth_rows[name] != rows[name] for name in rows):
            raise ValueError('the depth logs have other rows than the frames; compute them again')
        frames = depth if recipe['encoder'] == 'depth_anything_v2_s' else bridges.JoinedStacks(frames, depth, history)
    # The checkpoint's config says the frame size it reads: the closed loop renders frames of that size.
    config['source']['height'], config['source']['width'] = frames.shape[-2:]
    train_rows = [split(rows[name])[0] for name in paths]
    # Cross-fitted planes: each training log through the fold model that held its track out; the heldout tracks,
    # like the closed loop, through the model that saw every training track.
    folds = None
    if derived is not None and derived.folds:
        folds = torch.full((len(frames),), -1, dtype=torch.int8)
        for name in paths:
            folds[rows[name]] = derived.fold(name.split('/', 1)[1])
        # A track no fold held out was left out of the segmenter's training altogether, so the full model never saw
        # it either.
        through_full = [name for name in paths if derived.fold(name.split('/', 1)[1]) < 0]
        print(f'cross-fitted masks: {len(paths) - len(through_full)} of {len(paths)} logs through a fold model; '
              f'through the full model: {sorted({name.split("/", 1)[1] for name in through_full})}', flush=True)
    network, grad_steps = fit(config, frames, points, train_rows, recipe['augment'], recipe['epochs'], args.seed,
                              derived, folds)

    validation = torch.cat([torch.arange(part.start, part.stop) for part in (split(rows[name])[1] for name in paths)])
    train_frames = sum(part.stop - part.start for part in train_rows)
    report = {
        'recipe': {'file': args.recipe.name, **recipe}, 'seed': args.seed, 'train_logs': len(paths),
        'train_frames': train_frames,
        'train_tracks_validation': score(network, frames, points, on_road, validation, steering, device,
                                         derived=derived, folds=folds),
        'heldout': {name.removeprefix('heldout/'): score(network, frames, points, on_road, rows[name], steering, device,
                                                         derived=derived)
                    for name in heldout},
    }
    save(args.output, config, network, report['recipe'], train_frames, grad_steps)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
