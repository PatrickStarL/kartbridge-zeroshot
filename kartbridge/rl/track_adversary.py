"""A track-identity head on the encoder, with a signed objective for the encoder (domain-adversarial training).

The head always learns to name the training track of a transition from the encoder's features, on detached
features. What the encoder is asked to do depends on the mode:

- `confuse`: make the head's output close to uniform over the tracks, i.e. make the track hard to name. This is the
  confusion loss of Tzeng et al. (2015): the cross-entropy between the head's output and the uniform distribution.
  A gradient reversal layer on the head's own cross-entropy (Ganin and Lempitsky 2015) was tried first and blew
  up in a smoke run: the reversed cross-entropy has no upper bound, and the encoder raised it by inflating its
  features (head loss 85,000, encoder gradient 6e7 after 2,000 updates). The confusion loss is bounded below by
  ln K, so inflating the features gains the encoder nothing.
- `same`: lower the head's cross-entropy with the true track, i.e. make the track easy to name (the control arm).
- `detach`: nothing; the policy trains exactly as without the head, and the head only measures how well the track
  can be named during training.

The encoder's term is weighted by lambda, which ramps from 0 to `weight` as 2 / (1 + exp(-10 p)) - 1, p the share
of the run done (Ganin et al.). Losses are divided by ln K, so that one weight means the same for any number of
tracks K. The encoder's gradient from this term is clipped on its own, to the learner's `grad_clip`, after the TD
gradient was clipped as before, so that the TD update itself is the baseline's.

The head needs the track of every transition. The offline testbed (kartbridge/rl/offline.py) gives it: the index of the
log's track in the split it trains on. The online replay does not store it yet.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

MODES = ('confuse', 'same', 'detach')


def ramp(progress):
    """Ganin et al.'s schedule: 0 at the start of the run, close to 1 from about a third of it on."""
    return 2. / (1. + math.exp(-10. * min(max(progress, 0.), 1.))) - 1.


def confusion_loss(logits):
    """Cross-entropy between the head's output and the uniform distribution over the tracks, divided by ln K.

    It is 1 when the head cannot tell the tracks apart and larger otherwise.
    """
    return -F.log_softmax(logits, dim=1).mean(1).mean() / math.log(logits.shape[1])


class TrackAdversary:
    """The head, its optimizer and one update. `settings` is the training config's `track_adversary` section."""

    def __init__(self, settings, feature_size, tracks, learning_rate, grad_clip, device):
        if settings['mode'] not in MODES:
            raise ValueError(f"track_adversary.mode must be one of {MODES}, not {settings['mode']!r}")
        self.settings, self.tracks, self.grad_clip = settings, tracks, grad_clip
        hidden = settings.get('hidden', 256)
        # Created outside the learner's random stream, so the policy's initialization and sampling stay the
        # baseline's and the detach arm differs from the baseline only by the head that watches it.
        devices = [torch.device(device).index or 0] if torch.device(device).type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(settings.get('head_seed', 0))
            self.head = nn.Sequential(nn.Linear(feature_size, hidden), nn.ReLU(), nn.Linear(hidden, tracks)).to(device)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=learning_rate)

    def weight(self, grad_steps):
        if self.settings['mode'] == 'detach':
            return 0.
        return self.settings['weight'] * ramp(grad_steps / self.settings['ramp_updates'])

    def update(self, features, labels, encoder_parameters, grad_steps):
        """Train the head on this batch and add the encoder's weighted, clipped gradient to its `.grad`.

        Call after the TD loss's backward pass (with retain_graph) and its clipping, before the optimizer step.
        """
        head_parameters = list(self.head.parameters())
        logits = self.head(features.detach())
        head_loss = F.cross_entropy(logits, labels) / math.log(self.tracks)
        self.optimizer.zero_grad(set_to_none=True)
        head_loss.backward()
        torch.nn.utils.clip_grad_norm_(head_parameters, self.grad_clip)
        metrics = {'track_loss': float(head_loss.detach()),
                   'track_accuracy': float((logits.detach().argmax(1) == labels).float().mean())}

        # 0 when the encoder gets nothing (detach, or the start of the ramp): the learner rejects non-finite metrics.
        weight, encoder_norm, encoder_loss = self.weight(grad_steps), 0., 0.
        if weight > 0:
            encoder_parameters = [p for p in encoder_parameters if p.requires_grad]
            # The head reads the live features here, but only the encoder's gradient is taken: the head learns
            # from its own loss above and nothing else.
            encoder_logits = self.head(features)
            if self.settings['mode'] == 'confuse':
                objective = confusion_loss(encoder_logits)
            else:
                objective = F.cross_entropy(encoder_logits, labels) / math.log(self.tracks)
            encoder_loss = float(objective.detach())
            gradients = torch.autograd.grad(weight * objective, encoder_parameters, allow_unused=True)
            present = [g for g in gradients if g is not None]
            encoder_norm = float(torch.linalg.vector_norm(torch.stack([g.norm() for g in present]))) if present else 0.
            scale = min(1., self.grad_clip / (encoder_norm + 1e-6))
            for parameter, gradient in zip(encoder_parameters, gradients):
                if gradient is not None:
                    parameter.grad = gradient * scale if parameter.grad is None else parameter.grad + gradient * scale
        self.optimizer.step()
        return {**metrics, 'track_weight': weight, 'track_encoder_loss': encoder_loss,
                'track_encoder_grad_norm': encoder_norm}
