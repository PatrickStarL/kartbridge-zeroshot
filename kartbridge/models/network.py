"""Necessary classes from VIPTankz/BTR (MIT), revision 093ca77f08540d646f12fd942ee5fda763e0fd8a.
The IQN wrapper uses the fixed architecture and names required by the bundled checkpoint.
"""
import math
from math import sqrt
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import init
from torch.nn import functional as F

class FactorizedNoisyLinear(nn.Module):
    """ The factorized Gaussian noise layer for noisy-nets dqn. """

    def __init__(self, in_features: int, out_features: int, sigma_0=0.5, self_norm=False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.sigma_0 = sigma_0
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))
        if self_norm:
            self.reset_parameters_self_norm()
        else:
            self.reset_parameters()
        self.reset_noise()
        self.disable_noise()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        scale = 1 / sqrt(self.in_features)
        init.uniform_(self.weight_mu, -scale, scale)
        init.uniform_(self.bias_mu, -scale, scale)
        init.constant_(self.weight_sigma, self.sigma_0 * scale)
        init.constant_(self.bias_sigma, self.sigma_0 * scale)

    @torch.no_grad()
    def reset_parameters_self_norm(self) -> None:
        nn.init.normal_(self.weight_mu, std=1 / math.sqrt(self.out_features))
        if self.bias_mu is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_mu)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias_mu, -bound, bound)

    @torch.no_grad()
    def _get_noise(self, size: int) -> Tensor:
        noise = torch.randn(size, device=self.weight_mu.device)
        return noise.sign().mul_(noise.abs().sqrt_())

    @torch.no_grad()
    def reset_noise(self) -> None:
        epsilon_in = self._get_noise(self.in_features)
        epsilon_out = self._get_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    @torch.no_grad()
    def disable_noise(self) -> None:
        self.weight_epsilon[:] = 0
        self.bias_epsilon[:] = 0

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight_mu + self.weight_sigma * self.weight_epsilon, self.bias_mu + self.bias_sigma * self.bias_epsilon)

class Dueling(nn.Module):
    """ The dueling branch used in all nets that use dueling-dqn. """

    def __init__(self, value_branch, advantage_branch):
        super().__init__()
        self.flatten = nn.Flatten()
        self.value_branch = value_branch
        self.advantage_branch = advantage_branch

    def forward(self, x, advantages_only=False):
        x = self.flatten(x)
        advantages = self.advantage_branch(x)
        if advantages_only:
            return advantages
        value = self.value_branch(x)
        return value + (advantages - torch.mean(advantages, dim=1, keepdim=True))

class ImpalaCNNResidual(nn.Module):
    """
    Simple residual block used in the large IMPALA CNN.
    """

    def __init__(self, depth, norm_func, activation=nn.ReLU):
        super().__init__()
        self.activation = activation()
        self.conv_0 = norm_func(nn.Conv2d(in_channels=depth, out_channels=depth, kernel_size=3, stride=1, padding=1))
        self.conv_1 = norm_func(nn.Conv2d(in_channels=depth, out_channels=depth, kernel_size=3, stride=1, padding=1))

    def forward(self, x):
        x_ = self.conv_0(self.activation(x))
        x_ = self.conv_1(self.activation(x_))
        return x + x_

class ImpalaCNNBlock(nn.Module):
    """
    Three of these blocks are used in the large IMPALA CNN.
    """

    def __init__(self, depth_in, depth_out, norm_func, activation=nn.ReLU, layer_norm=False, layer_norm_shapes=False):
        super().__init__()
        self.layer_norm = layer_norm
        self.conv = nn.Conv2d(in_channels=depth_in, out_channels=depth_out, kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(3, 2, padding=1)
        if self.layer_norm:
            self.norm_layer1 = nn.LayerNorm(layer_norm_shapes[0])
        self.residual_0 = ImpalaCNNResidual(depth_out, norm_func=norm_func, activation=activation)
        self.residual_1 = ImpalaCNNResidual(depth_out, norm_func=norm_func, activation=activation)

    def forward(self, x):
        x = self.conv(x)
        if self.layer_norm:
            x = self.norm_layer1(x)
        x = self.max_pool(x)
        x = self.residual_0(x)
        x = self.residual_1(x)
        return x


class ImpalaCNNLargeIQN(nn.Module):
    """BTR IMPALA + noisy dueling IQN, with checkpoint-compatible layer names."""

    def __init__(self, in_depth, actions, model_size=2, spectral=True, device='cuda:0',
                 num_tau=8, linear_size=512, ncos=64, layer_norm=True, vector_input=False):
        super().__init__()
        self.device, self.actions, self.num_tau = device, actions, num_tau
        self.n_cos = ncos
        self.register_buffer('pis', torch.tensor(
            [np.pi * i for i in range(ncos)], dtype=torch.float32).reshape(1, 1, ncos))
        self.vector_input = vector_input
        if vector_input:
            # A state vector of in_depth entries instead of frames: two plain layers stand in for the CNN.
            self.conv = nn.Sequential(nn.Linear(in_depth, linear_size), nn.ReLU(),
                                      nn.Linear(linear_size, linear_size), nn.ReLU())
            self.conv_out_size = linear_size
        else:
            norm = torch.nn.utils.parametrizations.spectral_norm if spectral else lambda module: module
            depths = [in_depth, 16 * model_size, 32 * model_size, 32 * model_size]
            self.conv = nn.Sequential(
                *(ImpalaCNNBlock(depths[i], depths[i + 1], norm_func=norm) for i in range(3)),
                nn.AdaptiveMaxPool2d((6, 6)))
            self.conv.add_module('conv_activation', nn.ReLU())
            self.conv_out_size = 32 * model_size * 6 * 6
        self.cos_embedding = nn.Linear(ncos, self.conv_out_size)
        self.linear_layersV = nn.Sequential()
        self.linear_layersA = nn.Sequential()
        branches = [('V', self.linear_layersV, 1), ('A', self.linear_layersA, actions)]
        for name, branch, _ in branches:
            branch.add_module(f'fc1{name}', FactorizedNoisyLinear(self.conv_out_size, linear_size))
        if layer_norm:
            for name, branch, _ in branches:
                branch.add_module(f'LN_{name}', nn.LayerNorm(linear_size))
        for name, branch, _ in branches:
            branch.add_module(f'act{name}', nn.ReLU())
        for name, branch, outputs in branches:
            branch.add_module(f'fc2{name}', FactorizedNoisyLinear(linear_size, outputs))
        self.linear_layers = Dueling(self.linear_layersV, self.linear_layersA)
        self.to(device)

    def calc_cos(self, batch_size, n_tau=8):
        taus = torch.rand(batch_size, n_tau, 1, device=self.pis.device)
        return torch.cos(taus * self.pis), taus

    def encode(self, observation):
        if self.vector_input:
            return self.conv(observation.float())
        # A fixed mask on the frames (kartbridge/rl/input_mask.py) and a fixed linear eraser on the features
        # (kartbridge/rl/track_eraser.py), when the config asks for them (kartbridge/rl/learner.py, make_network).
        input_mask, eraser = getattr(self, 'input_mask', None), getattr(self, 'eraser', None)
        frames = observation.float() if input_mask is None else input_mask(observation.float())
        features = self.conv(frames / 255).flatten(1)
        return features if eraser is None else eraser(features)

    def quantiles(self, features):
        batch_size = features.shape[0]
        cosines, taus = self.calc_cos(batch_size, self.num_tau)
        embedding = torch.relu(self.cos_embedding(cosines.reshape(-1, self.n_cos)))
        embedding = embedding.reshape(batch_size, self.num_tau, self.conv_out_size)
        features = (features.unsqueeze(1) * embedding).reshape(-1, self.conv_out_size)
        quantiles = self.linear_layers(features).reshape(batch_size, self.num_tau, self.actions)
        return quantiles, taus

    def forward(self, observation):
        return self.quantiles(self.encode(observation))

    def qvals(self, observation):
        return self(observation)[0].mean(dim=1)
