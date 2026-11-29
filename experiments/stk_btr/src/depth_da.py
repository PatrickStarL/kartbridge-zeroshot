"""obs="depth_da" / "depth_da_dino": Depth Anything V2-Small (+ DINOv2-S features) on the game's RGB frames,
computed in the learner process.

Why here and not in the workers: one model copy on the GPU, one batched forward for all envs per step
(Step 0 benchmark: ~17 ms per batch of 8 at 266x140, fp16, while another run was training).

Pipeline per frame (same for SuperTuxKart now and Mario Kart later):
  RGB 280x150 -> area-resize 266x140 (worker) -> ImageNet normalize -> DA-V2-Small (fp16) -> relative inverse depth
  -> area-resize 140x75 -> per-frame min-max -> uint8 (near = bright), then a 4-frame stack like gray / depth_gt.
Min-max (not /max like depth_gt) because DA's disparity is only defined up to scale AND shift.

depth_da_dino adds, for the same normalized 266x140 input, DINOv2-S/14 (with registers) patch tokens:
  19 x 10 patches x 384 dims -> PCA to 16 dims (fit by dino_bench.py on training tracks, dino_pca.npz)
  -> clip at +-3 sigma -> uint8. The 16 x 10 x 19 = 3040 values are packed row-major into DINO_ROWS extra rows
  under the depth image, so every stacked frame carries its own features and Wii-RL's replay buffer is unchanged
  (it just sees taller frames). dino_net.py splits the rows again inside the network.
"""
import os
import sys
from pathlib import Path

import numpy as np

from stk_env import FRAMESTACK, OBS_H, OBS_W, DA_H, DA_W, STKRaceEnv, STKVecEnv

HERE = Path(__file__).resolve().parent
TP = HERE.parent / "third_party" / "Depth-Anything-V2"
WEIGHTS = os.path.expanduser("~/.cache/huggingface/hub/models--depth-anything--Depth-Anything-V2-Small/snapshots/"
                             "03876f8651c73a60fe4c2c48294e09fcb6838fcf/depth_anything_v2_vits.pth")
DINO_WEIGHTS = os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth")
DINO_PCA = HERE / "dino_pca.npz"

DINO_K, DINO_GH, DINO_GW = 16, DA_H // 14, DA_W // 14          # 16 PCA dims on a 10 x 19 patch grid
DINO_N = DINO_K * DINO_GH * DINO_GW                            # 3040 values per frame
DINO_ROWS = -(-DINO_N // OBS_W)                                # 22 rows of 140
OBS_KINDS = ("gray", "depth_gt", "depth_da", "depth_da_dino", "road_mask")


def frame_height(obs):
    return OBS_H + DINO_ROWS if obs == "depth_da_dino" else OBS_H


def load_dino(device):
    import torch
    sys.path.insert(0, str(TP))
    from depth_anything_v2.dinov2 import vit_small
    m = vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0, num_register_tokens=4,
                  interpolate_antialias=True, interpolate_offset=0.0)
    m.load_state_dict(torch.load(DINO_WEIGHTS, map_location="cpu"))
    return m.to(device).eval()


class DepthEstimator:
    def __init__(self, device=None, dino=False):
        import torch
        sys.path.insert(0, str(TP))
        from depth_anything_v2.dpt import DepthAnythingV2
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        m = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        m.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
        self.model = m.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.dino = None
        if dino:
            self.dino = load_dino(self.device)
            z = np.load(DINO_PCA)
            self.pmean = torch.tensor(z["mean"], device=self.device)              # (384,)
            self.pcomp = torch.tensor(z["components"], device=self.device)        # (16, 384)
            self.pscale = torch.tensor(z["scale"], device=self.device)            # (16,) = 3 sigma
        self.fh = OBS_H + (DINO_ROWS if dino else 0)

    def __call__(self, rgb):
        """rgb: uint8 (B, DA_H, DA_W, 3) -> uint8 (B, fh, OBS_W): normalized inverse depth [+ packed DINO rows]."""
        torch, F = self.torch, self.torch.nn.functional
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(0, 3, 1, 2).float().div_(255)
            x = (x - self.mean) / self.std
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                d = self.model(x)
                tok = self.dino.forward_features(x)["x_norm_patchtokens"] if self.dino is not None else None
            d = F.interpolate(d.float()[:, None], size=(OBS_H, OBS_W), mode="area")[:, 0]
            lo = d.amin(dim=(1, 2), keepdim=True)
            hi = d.amax(dim=(1, 2), keepdim=True)
            d = ((d - lo) / (hi - lo).clamp_min(1e-6)).clamp_(0, 1).mul_(255).to(torch.uint8)
            if tok is None:
                return d.cpu().numpy()
            B = x.shape[0]
            v = (tok.float() - self.pmean) @ self.pcomp.T                        # (B, 190, 16)
            v = (v / self.pscale).clamp_(-1, 1).mul_(127).add_(128).round_().to(torch.uint8)
            v = v.permute(0, 2, 1).reshape(B, DINO_N)                              # channel-major: (16, 10, 19)
            pad = torch.full((B, DINO_ROWS * OBS_W - DINO_N), 128, dtype=torch.uint8, device=self.device)
            rows = torch.cat([v, pad], 1).view(B, DINO_ROWS, OBS_W)
            return torch.cat([d, rows], 1).cpu().numpy()


class DepthDAVecEnv(STKVecEnv):
    """STKVecEnv whose workers send RGB; frames become depth here and are stacked like STKRaceEnv does
    (on reset the first frame is repeated FRAMESTACK times)."""

    def __init__(self, num_envs, seed=0, device=None, dino=False, **env_kwargs):
        env_kwargs["obs"] = "rgb_da"
        super().__init__(num_envs, seed=seed, **env_kwargs)
        self.est = DepthEstimator(device, dino=dino)
        self.stacks = np.zeros((num_envs, FRAMESTACK, self.est.fh, OBS_W), np.uint8)

    def reset(self):
        raw, infos = super().reset()
        d = self.est(raw[:, 0])
        self.stacks[:] = d[:, None]
        return self.stacks.copy(), infos

    def step_wait(self):
        raw, rewards, dones, truns, infos = super().step_wait()
        ended = np.flatnonzero(dones | truns)
        # one forward: current frames for all envs + terminal frames of envs whose episode just ended
        batch = raw[:, 0] if len(ended) == 0 else np.concatenate([raw[:, 0], infos["final_observation"][ended, 0]])
        d = self.est(batch)
        cur, fin = d[:self.num_envs], d[self.num_envs:]
        final = np.zeros_like(self.stacks)
        for j, i in enumerate(ended):
            final[i, :-1] = self.stacks[i, 1:]
            final[i, -1] = fin[j]
        self.stacks[:, :-1] = self.stacks[:, 1:]
        self.stacks[:, -1] = cur
        self.stacks[ended] = cur[ended][:, None]     # auto-reset envs: fresh stack from the new first frame
        infos["final_observation"] = final
        return self.stacks.copy(), rewards, dones, truns, infos


class DepthDAEnv:
    """Single-env version for eval / recording. Exposes the wrapped STKRaceEnv's attributes (race, state, ...)."""

    def __init__(self, device=None, dino=False, **kw):
        kw["obs"] = "rgb_da"
        self.env = STKRaceEnv(**kw)
        self.est = DepthEstimator(device, dino=dino)
        self.stack = np.zeros((FRAMESTACK, self.est.fh, OBS_W), np.uint8)
        self.last_rgb = None

    def __getattr__(self, k):
        return getattr(self.env, k)

    def reset(self):
        raw = self.env.reset()
        self.last_rgb = raw[0]
        self.stack[:] = self.est(raw)[0]
        return self.stack.copy()

    def step(self, a):
        raw, r, d, t, info = self.env.step(a)
        self.last_rgb = raw[0]
        self.stack[:-1] = self.stack[1:]
        self.stack[-1] = self.est(raw)[0]
        return self.stack.copy(), r, d, t, info


def make_env(obs="gray", device=None, **kw):
    """STKRaceEnv for gray / depth_gt, DepthDAEnv for depth_da[_dino]."""
    if obs in ("depth_da", "depth_da_dino"):
        return DepthDAEnv(device=device, dino=obs == "depth_da_dino", **kw)
    if obs == "road_mask":
        from road_mask_env import RoadMaskEnv
        kw.pop("augment_masks", None)
        return RoadMaskEnv(device=device, **kw)
    return STKRaceEnv(obs=obs, **kw)


def make_vec_env(num_envs, obs="gray", seed=0, device=None, **kw):
    if obs in ("depth_da", "depth_da_dino"):
        kw.pop("augment_masks", None)
        return DepthDAVecEnv(num_envs, seed=seed, device=device, dino=obs == "depth_da_dino", **kw)
    if obs == "road_mask":
        from road_mask_env import RoadMaskVecEnv
        return RoadMaskVecEnv(num_envs, seed=seed, device=device, **kw)
    kw.pop("augment_masks", None)
    return STKVecEnv(num_envs, seed=seed, obs=obs, **kw)
