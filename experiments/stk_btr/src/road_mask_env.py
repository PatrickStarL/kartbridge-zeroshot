"""obs="road_mask": the policy sees only a black / white road mask (+ the kart as a grey box), 140x75, 4-frame stack.

Mask = v9 (road_probe.py): a linear road probe on DINOv2-S patch tokens (trained on self-supervised driving labels),
then the v8 refinement steps. Before v9 it was (road_prob_v8.py, variant c): DINOv2-S clusters from 4 seeds around the kart (+ colour
check), guided filter, per-frame colour model (colour 0.65 / DINO 0.35), Canny-region averaging, divider bridging +
hysteresis. DINO runs batched on the GPU in the learner; the per-frame CPU part runs in a thread pool (OpenCV releases
the GIL). Values: road 255, not road 0, kart box 128 (the chase camera keeps the kart there in every game).

Training-time augmentation (augment=True):
  per race: camera / kart randomisation (sample_geom / apply_geom): road layer scale 0.9-1.2 about the bottom centre,
  shift up to 4 px sideways and -4..+8 px vertically; kart box 1-3x taller, 1-1.7x wider, bottom edge anywhere from
  67% to 100% of the image height, centre +-4% - so the policy does not depend on where STK draws the kart
  (Mario Kart's bike is lower and bigger).
  per frame, so the policy does not rely on perfect masks (real tracks and
Mario Kart give noisier masks than the generated tracks):
  - border shrink / grow (erode or dilate 1-3 px)            p = 0.5
  - holes inside the road (1-3 random ellipses)               p = 0.3
  - false road blobs outside the road (1-2 ellipses)          p = 0.3
  - ragged border (random pixels flipped along the border)    p = 0.3
  - small shift (up to 3 px in x and y)                       p = 0.3

Road memory: the mask is seeded from around the kart, so on its own it would call whatever the kart stands on "road"
(grass when the kart is off the track). Each race keeps a memory of its road (which DINO clusters and colours were
road while the kart was on it; initialised on the start grid, updated only while the area around the kart still
matches). When nothing around the kart matches, the kart is off the road: the mask shows the remembered road where it
is in view and the kart box on black.

Also logs how often a mask-based "on road" test agrees with the game's own is_on_road flag (used for the off-road
penalty): mask on-road = at least half of a strip just below the kart box is road.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from stk_env import FRAMESTACK, OBS_H, OBS_W, STKRaceEnv, STKVecEnv

HERE = Path(__file__).resolve().parent
CLUSTERS = HERE / "road_clusters.npz"      # k-means centres (16) fit on the 4 real training tracks (road_mask_v6.py)
KART = (0.50, 0.67, 0.44, 0.56)            # kart box, fractions of the frame (y0, y1, x0, x1)
UNDER = (0.67, 0.75, 0.44, 0.56)           # strip just below the kart box: mask-based on-road test
ROAD, KART_V = 255, 128


def _box_px(H, W, b):
    y0, y1, x0, x1 = b
    return slice(int(y0 * H), int(np.ceil(y1 * H))), slice(int(x0 * W), int(np.ceil(x1 * W)))


class RoadMasker:
    """Policy-input mask from the v9 road mask (road_probe.ProbeMasker: linear road probe on DINO + colour model +
    Canny regions + divider bridging + sky filter). Downscaled to 140x75: road 255, not road 0, kart box 128.
    No per-race memory is needed any more (the probe judges what the surface is, not whether it matches the last
    frames); reset_memory is kept as a no-op so callers do not change."""

    def __init__(self, device=None, threads=2, game="stk", n_streams=1, fast=True):
        # measured with the 8 game processes running: OpenCV's own threading + a big pool oversubscribe the CPU;
        # cv2 single-threaded + 2 pool threads was fastest (14 ms per 8 frames vs 38-47 ms with 8 threads)
        cv2.setNumThreads(1)
        from road_probe import ProbeMasker
        # fast: post-processing at the policy input size (140x75) instead of 266x140 (DINO still sees 266x140)
        self.pm = ProbeMasker(device, threads=threads, game=game, post_size=(OBS_W, OBS_H) if fast else None)
        self.game = game

    def reset_memory(self, stream):
        self.pm.mem.pop(stream, None)      # v9.5 colour memory (no-op for v9)

    def to_obs(self, road):
        m = road if road.shape == (OBS_H, OBS_W) else \
            (cv2.resize(road.astype(np.float32), (OBS_W, OBS_H), interpolation=cv2.INTER_AREA) >= 0.5)
        out = np.where(m, ROAD, 0).astype(np.uint8)
        out[_box_px(OBS_H, OBS_W, KART)] = KART_V
        return out

    def __call__(self, rgb, streams=None, update=None):
        """rgb uint8 (B, 140, 266, 3) -> masks uint8 (B, 75, 140), on_road flags (B,)"""
        road, on = self.pm(rgb)
        return np.stack([self.to_obs(r) for r in road]), on


# ---------------------------------------------------------------- per-race camera / kart randomisation
def sample_geom(rng):
    """One draw per race (like another game's camera): road layer scaled about the bottom centre and shifted;
    kart box resized and moved (covers SuperTuxKart's small kart near the centre to Mario Kart's big bike at the
    bottom)."""
    return dict(scale=rng.uniform(0.9, 1.2), dx=rng.uniform(-4, 4), dy=rng.uniform(-4, 8),
                kh=rng.uniform(1.0, 3.0), kw=rng.uniform(1.0, 1.7), kbot=rng.uniform(0.67, 1.0),
                kcx=rng.uniform(-0.04, 0.04))


def apply_geom(m, g):
    H, W = m.shape
    ys, xs = _box_px(H, W, KART)
    road = (m == ROAD).astype(np.uint8)
    road[ys, xs] = road[min(H - 1, ys.stop), xs][None, :]          # the road continues under the kart
    A = np.array([[g["scale"], 0, (1 - g["scale"]) * W / 2 + g["dx"]],
                  [0, g["scale"], (1 - g["scale"]) * H + g["dy"]]], np.float32)
    road = cv2.warpAffine(road, A, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    out = np.where(road > 0, ROAD, 0).astype(np.uint8)
    y0, y1, x0, x1 = KART
    h, w = (y1 - y0) * g["kh"], (x1 - x0) * g["kw"]
    cx = (x0 + x1) / 2 + g["kcx"]
    bot = g["kbot"]
    out[int(max(0, bot - h) * H):int(np.ceil(bot * H)), int(max(0, cx - w / 2) * W):int(np.ceil(min(1, cx + w / 2) * W))] = KART_V
    return out


def mask_on_road(mask):
    sl = _box_px(OBS_H, OBS_W, UNDER)
    return (mask[sl] == ROAD).mean() >= 0.5


def augment(m, rng):
    """m uint8 (75, 140) with values 0 / 128 / 255 -> noisy copy (kart box kept)"""
    road = (m == ROAD) | (m == KART_V)      # the kart sits on road: no artificial border around the box
    H, W = road.shape
    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        op = cv2.erode if rng.random() < 0.5 else cv2.dilate
        road = op(road.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    if rng.random() < 0.3 and road.any():
        ys, xs = np.nonzero(road)
        for _ in range(int(rng.integers(1, 4))):
            j = rng.integers(len(ys))
            hole = np.zeros((H, W), np.uint8)
            cv2.ellipse(hole, (int(xs[j]), int(ys[j])), (int(rng.integers(2, 8)), int(rng.integers(1, 5))),
                        float(rng.uniform(0, 180)), 0, 360, 1, -1)
            road &= ~hole.astype(bool)
    if rng.random() < 0.3 and (~road).any():
        ys, xs = np.nonzero(~road)
        for _ in range(int(rng.integers(1, 3))):
            j = rng.integers(len(ys))
            blob = np.zeros((H, W), np.uint8)
            cv2.ellipse(blob, (int(xs[j]), int(ys[j])), (int(rng.integers(2, 10)), int(rng.integers(1, 5))),
                        float(rng.uniform(0, 180)), 0, 360, 1, -1)
            road |= blob.astype(bool)
    if rng.random() < 0.3:
        edge = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        flip = edge & (rng.random((H, W)) < 0.35)
        road ^= flip
    if rng.random() < 0.3:
        dx, dy = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
        road = np.roll(np.roll(road, dy, 0), dx, 1)
    out = np.where(road, ROAD, 0).astype(np.uint8)
    out[m == KART_V] = KART_V
    return out


class RoadMaskVecEnv(STKVecEnv):
    """STKVecEnv whose workers send RGB; masks are made here (batched DINO + threaded CPU part) and stacked."""

    def __init__(self, num_envs, seed=0, device=None, augment_masks=True, **env_kwargs):
        env_kwargs["obs"] = "rgb_da"
        super().__init__(num_envs, seed=seed, **env_kwargs)
        self.masker = RoadMasker(device, n_streams=num_envs)
        self.aug = augment_masks
        self.rng = np.random.default_rng(seed + 12345)
        self.stacks = np.zeros((num_envs, FRAMESTACK, OBS_H, OBS_W), np.uint8)
        self.agree = self.compared = 0
        self.geom = [sample_geom(self.rng) if self.aug else None for _ in range(num_envs)]

    def _masks(self, rgb, streams=None, update=None):
        m, self.last_onroad = self.masker(rgb, streams, update)
        clean = m
        if self.aug:
            streams = list(range(len(m))) if streams is None else list(streams)
            m = np.stack([augment(apply_geom(x, self.geom[int(s)]), self.rng) for x, s in zip(m, streams)])
        return m, clean

    def reset(self):
        raw, infos = super().reset()
        for i in range(self.num_envs):
            self.masker.reset_memory(i)
        m, _ = self._masks(raw[:, 0])
        self.stacks[:] = m[:, None]
        return self.stacks.copy(), infos

    def step_wait(self):
        raw, rewards, dones, truns, infos = super().step_wait()
        ended = np.flatnonzero(dones | truns)
        # terminal frames first (old race's memory, no update), then reset the memory of envs that started a new race
        if len(ended):
            fin, fin_clean = self._masks(infos["final_observation"][ended, 0], streams=ended, update=[False] * len(ended))
            for i in ended:
                self.masker.reset_memory(int(i))
                if self.aug:
                    self.geom[int(i)] = sample_geom(self.rng)
        else:
            fin = np.zeros((0, OBS_H, OBS_W), np.uint8)
        m, clean = self._masks(raw[:, 0])
        cur = m
        # mask-based on-road vs the game's flag (non-terminal steps only: after a reset the frame is a new race)
        for i in range(self.num_envs):
            if i not in ended:
                self.agree += int(mask_on_road(clean[i]) == bool(infos["on_road"][i]))
                self.compared += 1
        final = np.zeros_like(self.stacks)
        for j, i in enumerate(ended):
            final[i, :-1] = self.stacks[i, 1:]
            final[i, -1] = fin[j]
        self.stacks[:, :-1] = self.stacks[:, 1:]
        self.stacks[:, -1] = cur
        self.stacks[ended] = cur[ended][:, None]
        infos["final_observation"] = final
        return self.stacks.copy(), rewards, dones, truns, infos

    def onroad_agreement(self, reset=True):
        a = self.agree / max(1, self.compared)
        if reset:
            self.agree = self.compared = 0
        return a


class RoadMaskEnv:
    """Single env for eval / recording (no augmentation, road memory reset every race)."""

    def __init__(self, device=None, game="stk", **kw):
        kw["obs"] = "rgb_da"
        self.env = STKRaceEnv(**kw)
        self.masker = RoadMasker(device, threads=1, game=game)
        self.stack = np.zeros((FRAMESTACK, OBS_H, OBS_W), np.uint8)
        self.last_rgb = None

    def __getattr__(self, k):
        return getattr(self.env, k)

    def reset(self):
        raw = self.env.reset()
        self.masker.reset_memory(0)
        self.last_rgb = raw[0]
        self.stack[:] = self.masker(raw)[0][0]
        return self.stack.copy()

    def step(self, a):
        raw, r, d, t, info = self.env.step(a)
        self.last_rgb = raw[0]
        if info.get("rescued"):                   # kart was moved: start the stack and colour memory fresh
            self.masker.reset_memory(0)
            self.stack[:] = self.masker(raw)[0][0]
            return self.stack.copy(), r, d, t, info
        self.stack[:-1] = self.stack[1:]
        self.stack[-1] = self.masker(raw)[0][0]
        return self.stack.copy(), r, d, t, info
