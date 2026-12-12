"""The contract's augmentations of labelled frames (configs/contract/dataset.json, docs/benchmark.md section 3.3).

A method lists the augmentations it uses; Augmentations applies them in the contract's order (AUGMENTATIONS). The
mirror flips the labels with the frames, so it is applied by the caller, which knows its labels: the road ahead for a
road model, the steering action for a Q-network, the motion for an odometry.
"""
import numpy as np
import torch
from torch import nn

# The contract's augmentations in the order they are applied: the image moves first, the colours change next, and
# the overlays come last, the HUD over everything else on the screen.
AUGMENTATIONS = ('mirror', 'shift_zoom', 'color_mix', 'vehicle', 'console_hud')


def mirror(frames, points, generator):
    """Flip half of the samples left to right; the lateral coordinate changes sign with them."""
    flip = torch.rand(frames.shape[0], generator=generator, device=frames.device) < 0.5
    frames = torch.where(flip[:, None, None, None], frames.flip(-1), frames)
    sign = torch.where(flip, -1., 1.)
    return frames, points * torch.stack([sign, torch.ones_like(sign)], dim=1)[:, None, :]


def color_mix(frames, generator):
    """Give every sample its own random linear color transform, gain and offset.

    Each output channel is a random convex mix of the input channels, so gray stays gray
    and a road can take any hue or lose its color altogether.
    """
    batch, channels, height, width = frames.shape
    device = frames.device
    images = frames.float().reshape(batch, channels // 3, 3, height, width) / 255
    mix = torch.rand(batch, 3, 3, generator=generator, device=device)
    mix = mix / mix.sum(2, keepdim=True)
    blend = torch.rand(batch, 1, 1, generator=generator, device=device)
    matrix = (1 - blend) * torch.eye(3, device=device) + blend * mix
    images = torch.einsum('bij,bfjhw->bfihw', matrix, images)
    gain = 0.6 + 0.8 * torch.rand(batch, 1, 1, 1, 1, generator=generator, device=device)
    offset = -0.15 + 0.3 * torch.rand(batch, 1, 1, 1, 1, generator=generator, device=device)
    return ((images * gain + offset).clamp(0, 1) * 255).reshape(batch, channels, height, width)


def shift_and_zoom(frames, generator):
    """Move every sample up or down by up to 11% of its height and zoom in by up to 25%: a camera a little higher,
    lower or with a narrower view. The road ahead in the kart's frame stays the label. No sideways shift: moving the
    image sideways is what an offset from the road looks like, which the model has to read."""
    batch, device = frames.shape[0], frames.device
    zoom = 1 + 0.25 * torch.rand(batch, generator=generator, device=device)
    # In grid_sample's coordinates the height spans 2, so 11% of it is 0.22.
    up_down = (2 * torch.rand(batch, generator=generator, device=device) - 1) * 0.22
    theta = torch.zeros(batch, 2, 3, device=device)
    theta[:, 0, 0] = 1 / zoom
    theta[:, 1, 1] = 1 / zoom
    theta[:, 1, 2] = up_down
    grid = nn.functional.affine_grid(theta, frames.shape, align_corners=False)
    return nn.functional.grid_sample(frames.float(), grid, padding_mode='border', align_corners=False)


def paint(frames, masks, colours):
    """Paint each sample's mask (height, width) in its colours (3, height, width) over every frame of its stack:
    an overlay stays at one place on the screen."""
    batch, channels, height, width = frames.shape
    images = frames.float().reshape(batch, channels // 3, 3, height, width)
    masks = torch.as_tensor(masks, device=frames.device)[:, None, None]
    colours = torch.as_tensor(colours, device=frames.device).float()[:, None]
    return torch.where(masks, colours, images).reshape(batch, channels, height, width)


# The overlays are drawn in the pixels of a 140x75 frame; a larger frame gets the same drawing scaled up, so that an
# overlay covers the same share of the screen at any resolution, as a console racer's HUD does.
OVERLAY_BASE = (75, 140)


def scaled_up(drawing, height, width):
    """A (mask, colours) drawing of OVERLAY_BASE's size, at (height, width) by nearest neighbour."""
    mask, colour = drawing
    rows = np.arange(height) * OVERLAY_BASE[0] // height
    columns = np.arange(width) * OVERLAY_BASE[1] // width
    return mask[rows][:, columns], colour[:, rows][:, :, columns]


def draw_text(mask, colour, rng, top, left, height, width):
    """Text-like marks in a box, as a racer's timer, lap count, rank or name tag look at our resolution: glyphs
    about 0.6 of the height wide, each a random coarse pattern of strokes, in one bright ink over a dark outline."""
    rows, columns = mask.shape
    marks = np.zeros_like(mask)
    glyph_width = max(2, round(0.6 * height))
    for x in range(left, min(left + width, columns) - glyph_width + 1, glyph_width + 1):
        pattern = rng.random((3, 2)) < 0.6
        glyph = pattern[np.arange(height) * 3 // height][:, np.arange(glyph_width) * 2 // glyph_width]
        bottom = min(top + height, rows)
        marks[top:bottom, x:x + glyph_width] |= glyph[:bottom - top]
    outline = marks.copy()
    outline[1:] |= marks[:-1]
    outline[:-1] |= marks[1:]
    outline[:, 1:] |= marks[:, :-1]
    outline[:, :-1] |= marks[:, 1:]
    colour[:, outline] = rng.integers(0, 50)
    colour[:, marks] = rng.integers(150, 256, 3)[:, None]
    mask |= outline


def draw_minimap(mask, colour, rng, top, left, height, width):
    """A minimap as a console racer draws it: the lap as a thin, light closed curve with no background, which looks
    like a road, and a few small coloured icons on it."""
    rows, columns = mask.shape
    angles = np.sort(rng.uniform(0, 2 * np.pi, 8))
    radii = rng.uniform(0.55, 1, 8)
    corners = np.stack([np.cos(angles) * radii, np.sin(angles) * radii], axis=1)
    closed = np.vstack([corners, corners[:1]])
    along = np.linspace(0, len(corners), 400, endpoint=False)
    segment = along.astype(int)
    share = (along - segment)[:, None]
    path = closed[segment] * (1 - share) + closed[segment + 1] * share
    ys = np.round(top + (path[:, 1] + 1) / 2 * (height - 1)).astype(int)
    xs = np.round(left + (path[:, 0] + 1) / 2 * (width - 1)).astype(int)
    curve = np.zeros_like(mask)
    thickness = int(rng.integers(1, 3))
    for dy in range(thickness):
        for dx in range(thickness):
            inside = (ys + dy < rows) & (xs + dx < columns)
            curve[ys[inside] + dy, xs[inside] + dx] = True
    colour[:, curve] = rng.integers(170, 256) - rng.integers(0, 20, 3)[:, None]
    mask |= curve
    for _ in range(int(rng.integers(1, 5))):
        point = int(rng.integers(len(ys)))
        size = int(rng.integers(2, 5))
        icon = np.zeros_like(mask)
        icon[ys[point]:ys[point] + size, xs[point]:xs[point] + size] = True
        colour[:, icon] = rng.integers(0, 256, 3)[:, None]
        mask |= icon


def console_hud_drawing(rng, height, width):
    """One overlay like a console racer's HUD, as a mask and its colours: text-like strips at the top (timer, lap), a
    large rank number in a bottom corner, name tags, and a minimap drawn as a thin curve that looks like a road
    (draw_text, draw_minimap). The test is a fixed overlay cut from a Mario Kart Wii frame, never drawn here
    (kartbridge.eval.standins' mkw hud)."""
    if (height, width) != OVERLAY_BASE:
        return scaled_up(console_hud_drawing(rng, *OVERLAY_BASE), height, width)
    mask = np.zeros((height, width), dtype=bool)
    colour = np.zeros((3, height, width), dtype=np.uint8)
    for _ in range(int(rng.integers(0, 3))):
        strip_height, strip_width = int(rng.integers(4, 9)), int(rng.integers(15, 56))
        left = int(rng.choice([rng.integers(0, 20), width - strip_width - rng.integers(0, 20)]))
        draw_text(mask, colour, rng, int(rng.integers(0, 16)), max(left, 0), strip_height, strip_width)
    if rng.random() < 0.7:
        rank_height = int(rng.integers(10, 19))
        rank_width = int(rank_height * rng.uniform(1.2, 2))
        left = int(rng.choice([rng.integers(0, 15), width - rank_width - rng.integers(0, 15)]))
        draw_text(mask, colour, rng, height - rank_height - int(rng.integers(0, 6)), max(left, 0),
                  rank_height, rank_width)
    for _ in range(int(rng.integers(0, 3))):
        draw_text(mask, colour, rng, int(rng.integers(5, 45)), int(rng.integers(0, width - 30)),
                  int(rng.integers(3, 6)), int(rng.integers(10, 31)))
    if rng.random() < 0.7:
        map_height, map_width = int(rng.integers(20, 41)), int(rng.integers(14, 31))
        left = int(rng.choice([rng.integers(0, int(0.4 * width)),
                               rng.integers(int(0.6 * width), width - map_width)]))
        draw_minimap(mask, colour, rng, int(rng.integers(10, height - map_height)), left, map_height, map_width)
    return mask, colour


def vehicle_drawing(rng, height, width):
    """One large vehicle over the bottom middle, as a mask and its colours, as a console racer's kart or bike and
    rider cover the near road: in a Mario Kart Wii frame at our resolution it is about 3 times as tall as tux in STK.
    Built from two ellipses and a box of random colours (kartbridge.eval.standins' mkw vehicle is the test)."""
    if (height, width) != OVERLAY_BASE:
        return scaled_up(vehicle_drawing(rng, *OVERLAY_BASE), height, width)
    mask = np.zeros((height, width), dtype=bool)
    colour = np.zeros((3, height, width), dtype=np.uint8)
    rows, columns = np.ogrid[:height, :width]
    vehicle_width = rng.uniform(0.14, 0.3) * width
    vehicle_height = rng.uniform(0.3, 0.6) * height
    centre = width / 2 + rng.uniform(-6, 6)
    bottom = height - rng.uniform(0, 8)
    body_top = bottom - 0.55 * vehicle_height
    # The body: an ellipse over the lower part.
    body = (((columns - centre) / (vehicle_width / 2)) ** 2
            + ((rows - (body_top + bottom) / 2) / ((bottom - body_top) / 2)) ** 2 <= 1)
    # The rider or the upper body: a narrower ellipse above it.
    rider = (((columns - centre) / (vehicle_width / 3.5)) ** 2
             + ((rows - (bottom - 0.75 * vehicle_height)) / (0.28 * vehicle_height)) ** 2 <= 1)
    # Wheels or a dark underside: a box at the bottom.
    wheels = (np.abs(columns - centre) <= vehicle_width / 4) & (rows >= bottom - 0.15 * vehicle_height) & (rows < bottom)
    for part, part_colour in ((body, rng.integers(0, 256, 3)), (rider, rng.integers(0, 256, 3)),
                              (wheels, rng.integers(0, 60, 3))):
        mask |= part
        colour[:, part] = part_colour[:, None]
    return mask, colour


class Overlays:
    """A bank of drawings made once by `draw` (console_hud_drawing or vehicle_drawing), each batch painted over half
    of its samples, a random drawing each, at the same place in every frame of the stack; the road ahead stays the
    label. Drawing anew for every batch cost about a fifth of a DINOv2 training step."""

    def __init__(self, draw, rng, height, width, device, count=4096):
        drawings = [draw(rng, height, width) for _ in range(count)]
        self.masks = torch.as_tensor(np.stack([mask for mask, _ in drawings]), device=device)
        self.colours = torch.as_tensor(np.stack([colour for _, colour in drawings]), device=device)

    def __call__(self, frames, generator):
        batch = frames.shape[0]
        chosen = torch.randint(len(self.masks), (batch,), generator=generator, device=frames.device)
        covered = torch.rand(batch, generator=generator, device=frames.device) < 0.5
        return paint(frames, self.masks[chosen] & covered[:, None, None], self.colours[chosen])


class Augmentations:
    """The augmentations of `names` other than the mirror, applied to a batch of frame stacks in the contract's order.

    The overlays are drawn once from `rng`, the HUD's bank before the vehicle's. Frames come back as floats in
    [0, 255] once any augmentation is on, as uint8 otherwise; the networks read both.
    """

    def __init__(self, names, rng, height, width, device):
        unknown = set(names) - set(AUGMENTATIONS)
        if unknown:
            raise ValueError(f'not augmentations of the contract: {sorted(unknown)}')
        self.names = [name for name in AUGMENTATIONS if name in names]
        self.console = Overlays(console_hud_drawing, rng, height, width, device) if 'console_hud' in names else None
        self.vehicle = Overlays(vehicle_drawing, rng, height, width, device) if 'vehicle' in names else None

    @property
    def mirror(self):
        return 'mirror' in self.names

    @property
    def changes_images(self):
        """Whether anything besides the mirror is on, that is whether calling this changes the frames."""
        return any(name != 'mirror' for name in self.names)

    def __call__(self, frames, generator):
        if 'shift_zoom' in self.names:
            frames = shift_and_zoom(frames, generator)
        if 'color_mix' in self.names:
            frames = color_mix(frames, generator)
        if self.vehicle is not None:
            frames = self.vehicle(frames, generator)
        # Last: a HUD is drawn over everything else on the screen.
        if self.console is not None:
            frames = self.console(frames, generator)
        return frames
