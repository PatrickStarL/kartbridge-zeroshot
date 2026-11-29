"""Two-stream BTR network for obs="depth_da_dino".

Input (B, 4, OBS_H + DINO_ROWS, OBS_W) uint8 from depth_da.py:
  rows [:OBS_H]  -> 4 stacked depth frames -> Wii-RL's IMPALA CNN, unchanged (2304 features, model_size 2)
  rows [OBS_H:]  -> 4 x (16 PCA dims, 10 x 19 patches) DINO grids -> 64-channel 10 x 19 map -> small conv branch
                    (2 x 3x3 conv, 64 ch) -> AdaptiveMaxPool 4 x 4 -> 1024 features
The two are concatenated before the IQN cosine embedding and the dueling noisy heads, which are rebuilt for the
wider input. Everything else (IQN, noisy nets, munchausen, PER) is Wii-RL's BTR as is.

patch_btr("depth_da_dino") swaps BTR.create_network so Agent builds this network; other obs keep the original.
"""
import torch
import torch.nn as nn

from depth_da import DINO_GH, DINO_GW, DINO_K, DINO_N, OBS_H

DINO_C, DINO_POOL = 64, 4


def _build(BTR):
    class DinoFusionIQN(BTR.ImpalaCNNLargeIQN):
        def __init__(self, in_depth, actions, model_size=2, spectral=True, device="cuda:0", num_tau=8, maxpool_size=6,
                     linear_size=512, ncos=64, layer_norm=True):
            super().__init__(in_depth, actions, model_size=model_size, spectral=spectral, device=device,
                             num_tau=num_tau, maxpool_size=maxpool_size, linear_size=linear_size, ncos=ncos,
                             layer_norm=layer_norm)
            norm = torch.nn.utils.parametrizations.spectral_norm if spectral else (lambda p: p)
            self.dino = nn.Sequential(
                norm(nn.Conv2d(in_depth * DINO_K, DINO_C, 3, padding=1)), nn.ReLU(),
                norm(nn.Conv2d(DINO_C, DINO_C, 3, padding=1)), nn.ReLU(),
                nn.AdaptiveMaxPool2d((DINO_POOL, DINO_POOL)))
            self.img_out_size = self.conv_out_size
            self.conv_out_size = self.img_out_size + DINO_C * DINO_POOL * DINO_POOL
            # heads rebuilt for the wider feature vector (same recipe as the parent)
            L = BTR.FactorizedNoisyLinear
            self.cos_embedding = nn.Linear(self.n_cos, self.conv_out_size)
            V, A = nn.Sequential(), nn.Sequential()
            V.add_module("fc1V", L(self.conv_out_size, self.linear_size))
            A.add_module("fc1A", L(self.conv_out_size, self.linear_size))
            if self.layer_norm:
                V.add_module("LN_V", nn.LayerNorm(self.linear_size))
                A.add_module("LN_A", nn.LayerNorm(self.linear_size))
            V.add_module("actV", nn.ReLU()); A.add_module("actA", nn.ReLU())
            V.add_module("fc2V", L(self.linear_size, 1)); A.add_module("fc2A", L(self.linear_size, actions))
            self.linear_layersV, self.linear_layersA = V, A
            self.linear_layers = BTR.Dueling(V, A)
            self.to(device)

        def forward(self, inputt, advantages_only=False):
            B, S = inputt.shape[:2]
            x = inputt.float() / 255
            img = self.conv(x[:, :, :OBS_H]).view(B, -1)
            g = x[:, :, OBS_H:].reshape(B, S, -1)[:, :, :DINO_N]
            g = (g.reshape(B, S * DINO_K, DINO_GH, DINO_GW) - 0.5) * 2          # back to about [-1, 1]
            feat = torch.cat([img, self.dino(g).view(B, -1)], 1)
            cos, taus = self.calc_cos(B, self.num_tau)
            cos = cos.view(B * self.num_tau, self.n_cos)
            cos_x = torch.relu(self.cos_embedding(cos)).view(B, self.num_tau, self.conv_out_size)
            feat = (feat.unsqueeze(1) * cos_x).view(B * self.num_tau, self.conv_out_size)
            out = self.linear_layers(feat)
            return out.view(B, self.num_tau, self.actions), taus

    return DinoFusionIQN


def patch_btr(obs):
    """Call before constructing BTR.Agent."""
    if obs != "depth_da_dino":
        return
    import BTR
    if getattr(BTR, "_dino_patched", False):
        return
    Net = _build(BTR)

    def create_network(input_dims, n_actions, spectral_norm, device, model_size, maxpool_size,
                       linear_size, num_tau, ncos, layer_norm=True):
        return Net(input_dims[0], n_actions, spectral=spectral_norm, device=device, model_size=model_size,
                   num_tau=num_tau, maxpool_size=maxpool_size, linear_size=linear_size, ncos=ncos,
                   layer_norm=layer_norm)
    BTR.create_network = create_network
    BTR._dino_patched = True
