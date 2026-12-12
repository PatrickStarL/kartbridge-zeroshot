"""Road model encoders that read Depth Anything V2 Small's estimated depth (Jianuo's rows of the table, layer 1):
the depth alone read by BTR's convolutional trunk trained from scratch (encoder 'depth_anything_v2_s'), and frozen
DINOv2's patch features with the depth's patch embedding beside them ('dinov2+depth_anything_v2_s').

In the closed loop both read the same RGB stack as every other road model and run Depth Anything on it, so the
pipeline drives them unchanged. Training reads the depth computed once per logged frame (tools/run/depth_logs.py,
the same DepthFrames.per_frame, stored as uint8 in logs laid out as the contract's), because running Depth Anything in
every training step costs several DINOv2 steps: a stack of `history` depth channels for the depth encoder, or RGB and
depth side by side per frame (4 channels a frame) for DINOv2 with depth. The encoders tell the inputs apart by their
channel count.

Depth Anything always reads the frame at DEPTH_INPUT, the contract's 140x75 frame scaled up twice to a multiple of
its 14-pixel patch, whatever size the frame comes at, and the depth is scaled back to the frame's size: the logged
140x75 frames and the frames DINOv2 with depth reads scaled up twice get the same estimate.
"""
import numpy as np
import torch
from torch import nn

from ..data.augment import AUGMENTATIONS, Overlays, color_mix, console_hud_drawing, shift_and_zoom, vehicle_drawing
from .network import ImpalaCNNBlock

DEPTH_ANYTHING = 'depth-anything/Depth-Anything-V2-Small-hf'
DEPTH_INPUT = (154, 280)
ENCODERS = ('depth_anything_v2_s', 'dinov2+depth_anything_v2_s')


def channels_per_frame(encoder):
    """The channels of one logged frame a training batch holds for this encoder: depth 1, RGB and depth 4."""
    return {'depth_anything_v2_s': 1, 'dinov2+depth_anything_v2_s': 4}[encoder]


class DepthFrames(nn.Module):
    """Single frames through a frozen Depth Anything V2 Small: the relative inverse depth, scaled per frame to [0, 1]
    (the estimate is only known up to a scale and a shift), near is high; one channel per frame."""

    def __init__(self):
        super().__init__()
        from transformers import AutoModelForDepthEstimation
        # From the Hugging Face cache after the first download (Apache-2.0).
        self.model = AutoModelForDepthEstimation.from_pretrained(DEPTH_ANYTHING)
        self.model.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def per_frame(self, images):
        """(n, 3, H, W) single frames in [0, 1] -> (n, 1, H, W) depth in [0, 1]."""
        height, width = images.shape[-2:]
        scaled = nn.functional.interpolate(images.float(), size=DEPTH_INPUT, mode='bilinear', align_corners=False)
        scaled = (scaled - self.mean) / self.std
        with torch.autocast('cuda', dtype=torch.float16, enabled=images.is_cuda):
            depth = self.model(pixel_values=scaled).predicted_depth
        depth = nn.functional.interpolate(depth.float()[:, None], size=(height, width), mode='bilinear',
                                          align_corners=False)
        low = depth.flatten(1).amin(1).view(-1, 1, 1, 1)
        high = depth.flatten(1).amax(1).view(-1, 1, 1, 1)
        return (depth - low) / (high - low + 1e-6)


class DepthTrunk(nn.Module):
    """Estimated depth of the stack -> BTR's convolutional trunk on one channel per frame. Takes the RGB stack (3
    channels a frame; Depth Anything runs here) or depth computed beforehand (1 channel a frame), in [0, 1]."""

    def __init__(self, frames, size):
        super().__init__()
        norm = torch.nn.utils.parametrizations.spectral_norm
        depths = [frames, 16 * size, 32 * size, 32 * size]
        self.frames = frames
        self.depth = DepthFrames()
        self.blocks = nn.Sequential(*(ImpalaCNNBlock(depths[i], depths[i + 1], norm_func=norm) for i in range(3)))

    def train(self, mode=True):
        super().train(mode)
        self.depth.model.eval()
        return self

    def forward(self, frames):
        if frames.shape[1] != self.frames:
            batch, _, height, width = frames.shape
            frames = self.depth.per_frame(frames.reshape(batch * self.frames, 3, height, width)).reshape(
                batch, self.frames, height, width)
        return self.blocks(frames)


class DinoDepth(nn.Module):
    """Frozen DINOv2's patch features of every frame with the estimated depth beside them: each frame's depth cut into
    the same 14-pixel patches and embedded by a trained linear patch embedding (as a ViT embeds its pixels), then
    joined to DINOv2's channels. A 1x1 convolution follows in RoadNet, as for DINOv2 alone. Takes the RGB stack or
    the RGBD stack (4 channels a frame, depth computed beforehand), in [0, 1]."""

    DEPTH_CHANNELS = 64

    def __init__(self, frames):
        super().__init__()
        from .road_model import DinoFrames
        self.frames = frames
        self.dino = DinoFrames(frames)
        self.depth = DepthFrames()
        self.embed = nn.Conv2d(1, self.DEPTH_CHANNELS, kernel_size=14, stride=14)

    def train(self, mode=True):
        super().train(mode)
        self.dino.model.eval()
        self.depth.model.eval()
        return self

    def forward(self, frames):
        batch, channels, height, width = frames.shape
        per_frame = channels // self.frames
        singles = frames.reshape(batch * self.frames, per_frame, height, width)
        rgb = singles[:, :3]
        features = self.dino.per_frame(rgb)
        depth = singles[:, 3:] if per_frame == 4 else self.depth.per_frame(rgb)
        # DINOv2 read the frame scaled up to a multiple of 14; the depth is cut on the same grid.
        depth = nn.functional.interpolate(depth, size=(features.shape[-2] * 14, features.shape[-1] * 14),
                                          mode='bilinear', align_corners=False)
        joined = torch.cat([features, self.embed(depth)], dim=1)
        return joined.reshape(batch, -1, *joined.shape[-2:])


def encoder_modules(encoder, frames, size, pool):
    """RoadNet's conv for these encoders: the first three modules give the feature map, as the Impala blocks do."""
    if encoder == 'depth_anything_v2_s':
        return nn.Sequential(DepthTrunk(frames, size), nn.Identity(), nn.Identity(), pool, nn.ReLU())
    return nn.Sequential(DinoDepth(frames), nn.Conv2d(frames * (384 + DinoDepth.DEPTH_CHANNELS), 32 * size, 1),
                         nn.ReLU(), pool, nn.ReLU())


def join_rgbd(rgb, depth, history):
    """(batch, 3 * history) RGB stacks and (batch, history) depth stacks -> (batch, 4 * history), RGBD per frame."""
    batch, _, height, width = rgb.shape
    return torch.cat([rgb.reshape(batch, history, 3, height, width), depth.reshape(batch, history, 1, height, width)],
                     dim=2).reshape(batch, 4 * history, height, width)


def split_rgbd(frames, history):
    batch, _, height, width = frames.shape
    per_frame = frames.reshape(batch, history, 4, height, width)
    return per_frame[:, :, :3].reshape(batch, 3 * history, height, width), per_frame[:, :, 3]


class JoinedStacks:
    """Two sets of stacks with the same rows (kartbridge.data.logs.Stacks): the logged RGB stacks and their depth
    stacks, read as RGBD stacks."""

    def __init__(self, rgb, depth, history):
        if rgb.shape[0] != depth.shape[0] or rgb.shape[2:] != depth.shape[2:]:
            raise ValueError(f'the depth logs do not match the frames: {tuple(depth.shape)} beside {tuple(rgb.shape)}')
        self.rgb, self.depth, self.history = rgb, depth, history
        self.shape = (rgb.shape[0], 4 * history, *rgb.shape[2:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows):
        return join_rgbd(self.rgb[rows], self.depth[rows], self.history)


class DepthAugmentations:
    """The contract's augmentations (kartbridge.data.augment.Augmentations) for depth stacks (1 channel a frame) and
    RGBD stacks (4), other than the mirror, which fits any channels. The shift and zoom moves every channel alike;
    the colour mix changes the RGB only; an overlay covers the same pixels in the RGB and the depth, the vehicle as
    the nearest thing on the screen (0.85 to 1 of the depth range), the HUD at the grey of its colours. The overlay
    banks are drawn from `rng` as Augmentations draws them, the HUD's before the vehicle's."""

    def __init__(self, names, rng, height, width, device, per_frame, history):
        unknown = set(names) - set(AUGMENTATIONS)
        if unknown:
            raise ValueError(f'not augmentations of the contract: {sorted(unknown)}')
        self.names = [name for name in AUGMENTATIONS if name in names]
        self.per_frame, self.history = per_frame, history
        self.console = Overlays(console_hud_drawing, rng, height, width, device) if 'console_hud' in names else None
        self.vehicle = Overlays(vehicle_drawing, rng, height, width, device) if 'vehicle' in names else None

    @property
    def mirror(self):
        return 'mirror' in self.names

    def _overlay(self, rgb, depth, bank, near, generator):
        batch, device = depth.shape[0], depth.device
        chosen = torch.randint(len(bank.masks), (batch,), generator=generator, device=device)
        covered = torch.rand(batch, generator=generator, device=device) < 0.5
        masks = bank.masks[chosen] & covered[:, None, None]
        if near:
            value = (255 * (0.85 + 0.15 * torch.rand(batch, generator=generator, device=device))).view(-1, 1, 1, 1)
        else:
            value = bank.colours[chosen].float().mean(1, keepdim=True)
        depth = torch.where(masks[:, None], value, depth)
        if rgb is not None:
            from ..data.augment import paint
            rgb = paint(rgb, masks, bank.colours[chosen])
        return rgb, depth

    def __call__(self, frames, generator):
        frames = frames.float()
        if 'shift_zoom' in self.names:
            frames = shift_and_zoom(frames, generator)
        if self.per_frame == 4:
            rgb, depth = split_rgbd(frames, self.history)
        else:
            rgb, depth = None, frames
        if 'color_mix' in self.names and rgb is not None:
            rgb = color_mix(rgb, generator)
        if self.vehicle is not None:
            rgb, depth = self._overlay(rgb, depth, self.vehicle, True, generator)
        # Last: a HUD is drawn over everything else on the screen.
        if self.console is not None:
            rgb, depth = self._overlay(rgb, depth, self.console, False, generator)
        return depth if rgb is None else join_rgbd(rgb.float(), depth, self.history)


def depth_of_frames(model, frames, device, batch_size=256):
    """(n, 3, H, W) uint8 logged frames -> (n, 1, H, W) uint8 depth, by DepthFrames.per_frame."""
    out = np.empty((len(frames), 1, *frames.shape[-2:]), dtype=np.uint8)
    for start in range(0, len(frames), batch_size):
        chunk = torch.as_tensor(np.asarray(frames[start:start + batch_size]), device=device).float() / 255
        out[start:start + batch_size] = (model.per_frame(chunk) * 255).round().clamp(0, 255).byte().cpu().numpy()
    return out
