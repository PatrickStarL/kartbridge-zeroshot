"""BTR-style Munchausen IQN with the contract's augmentations, and a frozen policy."""
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import ColorJitter

from ..contract import tracks
from ..data.augment import Augmentations
from ..env.geometry import GEOMETRY_SIZE, LOOKAHEADS, POINT_SCALE
from ..env.source import controls
from ..models.network import FactorizedNoisyLinear, ImpalaCNNLargeIQN
from ..models.road_model import road_head
from .input_mask import InputMask
from .track_adversary import TrackAdversary
from .track_eraser import LinearEraser, freeze_encoder


def make_network(config, cls=ImpalaCNNLargeIQN, num_tau=8):
    """The Q-network; with source.observation set to geometry (the true road, a teacher) it reads the teacher's
    state vector, not frames."""
    vector_input = config['source'].get('observation') == 'geometry'
    in_depth = GEOMETRY_SIZE if vector_input else 3 * config['source']['history']
    network = cls(in_depth=in_depth, actions=len(controls(config['source'])),
                  model_size=config['network']['model_size'], linear_size=config['network']['linear_size'],
                  device=config['network']['device'], num_tau=num_tau, vector_input=vector_input)
    # The track-erasure study's two fixed changes, kept in the network's buffers so that a saved policy carries them.
    if config['network'].get('feature_eraser'):
        network.eraser = LinearEraser(network.conv_out_size).to(network.device)
    if config['network'].get('input_mask'):
        source = config['source']
        network.input_mask = InputMask(in_depth, source['height'], source['width']).to(network.device)
    return network


def noise(network, enabled):
    for module in network.modules():
        if isinstance(module, FactorizedNoisyLinear):
            module.reset_noise() if enabled else module.disable_noise()


def mirror(batch, flip, actions):
    """Flip the chosen transitions left to right; the steering action flips with the frames.

    The steering levels are symmetric around straight, so a mirrored frame with the mirrored action is a
    transition of the mirrored track, with the same reward. `actions` is the number of steering levels. Road labels
    change the sign of their lateral coordinate.
    """
    for key in ('obs', 'next_obs'):
        batch[key] = torch.where(flip[:, None, None, None], batch[key].flip(-1), batch[key])
    batch['action'] = torch.where(flip, actions - 1 - batch['action'], batch['action'])
    if 'points' in batch:
        lateral = torch.where(flip[:, None], -batch['points'][..., 0], batch['points'][..., 0])
        batch['points'] = torch.stack((lateral, batch['points'][..., 1]), dim=-1)


class FixedIQN(ImpalaCNNLargeIQN):
    def calc_cos(self, batch_size, n_tau=64):
        taus = ((torch.arange(n_tau, device=self.pis.device, dtype=torch.float32) + .5) / n_tau)
        taus = taus.view(1, n_tau, 1).expand(batch_size, -1, -1)
        return torch.cos(taus * self.pis), taus


class PolicyOnly:
    """Loads only network weights: no optimizer, replay, exploration, or learning."""
    def __init__(self, config, weights):
        device = torch.device(config['network']['device'])
        devices = [device.index or 0] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            self.network = make_network(config, FixedIQN, num_tau=64)
        self.network.load_state_dict(weights)
        noise(self.network, False)
        self.network.eval()

    @torch.inference_mode()
    def q_values(self, observation):
        tensor = torch.as_tensor(observation, device=self.network.device)
        if tensor.ndim in (1, 3):  # one state vector or one stack of frames
            tensor = tensor.unsqueeze(0)
        return self.network.qvals(tensor).cpu().numpy()

    def action(self, observation):
        return int(self.q_values(observation)[0].argmax())


class Learner:
    def __init__(self, config):
        self.config = config
        self.cfg = config['training']
        # The original BTR baseline's colour jitter, which is not one of the contract's augmentations.
        augmentation = self.cfg.get('rgb_augmentation')
        self.augmentation = ColorJitter(**augmentation) if augmentation else None
        source = config['source']
        self.augmentations = Augmentations(self.cfg.get('augment', []), np.random.default_rng(config['seed']),
                                           source['height'], source['width'], config['network']['device'])
        self.online = make_network(config)
        # A frozen encoder from a trained policy, with a fixed eraser on its features (kartbridge/rl/track_eraser.py):
        # only the Q head learns.
        if config['network'].get('feature_eraser'):
            freeze_encoder(self.online, config['network']['feature_eraser'], config['seed'])
        if config['network'].get('input_mask'):
            mask = torch.load(config['network']['input_mask'], map_location='cpu', weights_only=True)
            self.online.input_mask.keep.copy_(mask['keep'])
            self.online.input_mask.fill.copy_(mask['fill'])
        self.target = make_network(config)
        self.target.requires_grad_(False)
        self.target.eval()
        # An auxiliary head on the encoder that regresses the road ahead from simulator labels, as the road
        # models do. The labels are used in this loss only; the policy still acts on frames alone.
        self.road_head = None
        self.parameters = [parameter for parameter in self.online.parameters() if parameter.requires_grad]
        if self.cfg.get('road_head'):
            self.road_head = road_head(config['network']).to(self.online.device)
            self.parameters += list(self.road_head.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=config['network']['learning_rate'],
                                          eps=.005 / config['network']['batch_size'])
        # A head that names the training track from the encoder's features, with a signed gradient into the
        # encoder (kartbridge/rl/track_adversary.py). Its own optimizer; the TD update is left as it was. Its classes
        # are the tracks of the split the learner trains on.
        self.track_adversary = None
        if self.cfg.get('track_adversary'):
            split = config['offline']['split'] if 'offline' in config else config['source']['train_split']
            self.track_adversary = TrackAdversary(
                self.cfg['track_adversary'], self.online.conv_out_size, len(tracks(split)),
                config['network']['learning_rate'], self.cfg['grad_clip'], self.online.device)
        self.grad_steps = 0
        self.target_syncs = 0
        self.sync_target()

    def load(self, saved):
        """Continue from a saved policy. The optimizer state and the replay are not saved and start fresh."""
        self.online.load_state_dict(saved['online'])
        if self.road_head is not None:
            self.road_head.load_state_dict(saved['road_head'])
        self.grad_steps = saved['grad_steps']
        self.sync_target()

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())
        self.target_syncs += 1

    def epsilon(self, valid_steps):
        fraction = np.clip((valid_steps - self.cfg['learning_starts']) / self.cfg['epsilon_steps'], 0, 1)
        return float(1 + fraction * (self.cfg['epsilon_final'] - 1))

    def beta(self):
        horizon = max(1, (self.cfg['schedule_steps'] - self.cfg['learning_starts']) / self.cfg['update_every'])
        return float(self.cfg['per_beta'] + (1 - self.cfg['per_beta']) * min(self.grad_steps / horizon, 1))

    @torch.no_grad()
    def action(self, observation, valid_steps, rng):
        if rng.random() < self.epsilon(valid_steps):
            return int(rng.integers(len(controls(self.config['source'])))), 'random'
        # Actor inference must not update spectral-normalization buffers.
        self.online.eval()
        noise(self.online, True)
        tensor = torch.as_tensor(observation, device=self.online.device).unsqueeze(0)
        action = int(self.online.qvals(tensor).argmax(1).item())
        self.online.train()
        return action, 'network'

    def update(self, replay, rng):
        beta = self.beta()
        indices, arrays = replay.sample(self.config['network']['batch_size'], beta, rng)
        batch = {key: torch.as_tensor(value, device=self.online.device)
                 for key, value in arrays.items() if key != 'episode'}
        if self.augmentations.mirror:
            flip = torch.rand(len(batch['action']), device=self.online.device) < 0.5
            mirror(batch, flip, len(self.config['source']['steering']))
        if self.augmentation is not None:
            # One sampled transform for all RGB frames in both sides of each batch.
            # Replay stays raw uint8; actor and evaluation also receive raw RGB.
            batch_size, channels, height, width = batch['obs'].shape
            pair = torch.stack((batch['obs'], batch['next_obs']), dim=1)
            pair = self.augmentation(pair.reshape(-1, 3, height, width))
            batch['obs'], batch['next_obs'] = pair.reshape(batch_size, 2, channels, height, width).unbind(1)
        if self.augmentations.changes_images:
            # One transform per transition, shared by its frames on both sides: the same camera shift, colours and
            # overlays before and after the step.
            both = self.augmentations(torch.cat((batch['obs'], batch['next_obs']), dim=1), None)
            batch['obs'], batch['next_obs'] = both.chunk(2, dim=1)
        self.online.train()
        noise(self.online, True)
        noise(self.target, True)
        features = self.online.encode(batch['obs'])
        quantiles, taus = self.online.quantiles(features)
        temperature = self.cfg['entropy_temperature']
        with torch.no_grad():
            next_quantiles, _ = self.target(batch['next_obs'])
            next_q = next_quantiles.mean(1)
            next_log_pi = temperature * F.log_softmax(next_q / temperature, dim=1)
            next_pi = F.softmax(next_q / temperature, dim=1)
            bootstrap = (next_pi[:, None, :] * (next_quantiles - next_log_pi[:, None, :])).sum(2)
            current_log_pi = temperature * F.log_softmax(quantiles.detach().mean(1) / temperature, dim=1)
            addon = current_log_pi.gather(1, batch['action'][:, None]).clamp(-1, 0)
            rewards = batch['reward'][:, None] + self.cfg['munchausen_alpha'] * addon
            targets = (rewards + batch['discount'][:, None] * bootstrap)[:, None, :]
        predicted = quantiles.gather(2, batch['action'][:, None, None].expand(-1, quantiles.shape[1], 1))
        errors = targets - predicted
        absolute = errors.abs()
        huber = torch.where(absolute <= 1, .5 * errors.square(), absolute - .5)
        per_sample = ((taus - (errors.detach() < 0).float()).abs() * huber).sum(1).mean(1)
        loss = (per_sample * batch['weight']).mean()
        metrics = {'loss': float(loss.detach())}
        if self.road_head is not None:
            predicted_points = self.road_head(features).reshape(-1, len(LOOKAHEADS), 2)
            # Rows whose label is not finite are left out: about one frame in 80,000 on the add-on tracks
            # has such a label, and one of them made the gradient of a whole update non-finite.
            finite = torch.isfinite(batch['points']).flatten(1).all(1)
            per_row = F.smooth_l1_loss(predicted_points, torch.nan_to_num(batch['points']) / POINT_SCALE,
                                       reduction='none').mean((1, 2))
            road_loss = (per_row * finite).sum() / finite.sum().clamp(min=1)
            loss = loss + self.cfg['road_head']['weight'] * road_loss
            metrics['road_loss'] = float(road_loss.detach())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward(retain_graph=self.track_adversary is not None)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.cfg['grad_clip'], error_if_nonfinite=True)
        metrics.update(td_error=float(absolute.detach().mean()), mean_q=float(quantiles.detach().mean()),
                       grad_norm=float(grad_norm), beta=beta)
        if self.track_adversary is not None:
            if 'track' not in batch:
                raise ValueError('track_adversary needs the track of each transition; only kartbridge.rl.offline gives it')
            metrics.update(self.track_adversary.update(features, batch['track'], list(self.online.conv.parameters()),
                                                       self.grad_steps))
        if not all(np.isfinite(value) for value in metrics.values()):
            raise FloatingPointError(f'Nonfinite learner metrics: {metrics}')
        self.optimizer.step()
        replay.update_priorities(indices, absolute.detach().sum(1).mean(1).cpu().numpy())
        self.grad_steps += 1
        if self.grad_steps % self.cfg['target_every'] == 0:
            self.sync_target()
        return {**metrics, 'grad_steps': self.grad_steps, 'target_syncs': self.target_syncs}
