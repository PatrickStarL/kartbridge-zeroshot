"""The modular pipeline: road models read the road ahead from frames, a teacher steers on what they read.

RoadReader turns a frame stack into the road ahead, as the mean over several road models and, with `mirror`, over
each frame and its mirror image. Road models on a frozen DINOv2 share its features: each frame goes through DINOv2
once, and its features are kept for the next decisions, whose stacks hold the same frames moved on by one. Pipeline
adds the teacher and the speed it is given: a constant, or what a learned odometry reads from the same frames.
"""
from collections import OrderedDict

import numpy as np
import torch

from ..data.logs import shrink_observation
from ..env.geometry import LOOKAHEADS, POINT_SCALE, SPEED_SCALE
from ..models.odometry import load_odometry
from ..models.road_model import DinoFrames, RoadPolicy
from ..rl.learner import PolicyOnly
from ..runtime import configure

# Frames whose DINOv2 features are kept: a decision's stack of four and its mirror image, with room to spare.
FEATURE_CACHE = 16


class RoadReader:
    """Frames -> the road ahead in the kart's frame, in metres: the mean of the road models' readings."""

    def __init__(self, paths, mirror=False, device=None):
        device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.models = []
        for path in paths:
            saved = torch.load(path, map_location='cpu', weights_only=True)
            self.config = configure(saved['config'], device)
            if 'student' in saved:
                # A student of kartbridge.rl.distill: its trunk and road head are a road model's.
                weights = {name.replace('road.', 'head.', 1): weight for name, weight in saved['student'].items()
                           if not name.startswith('policy.')}
            else:
                weights = saved['road_model']
            self.models.append(RoadPolicy(self.config, weights))
        self.mirror = mirror
        self.sharing = self._sharing_backbone()
        self.others = [model for model in self.models if not any(model is shared for shared in self.sharing)]
        self.features = OrderedDict()

    def _sharing_backbone(self):
        """The models that read their frames through one frozen DINOv2, the first such model's: they share its pass."""
        sharing = []
        for model in self.models:
            network = model.network
            if not isinstance(network.conv[0], DinoFrames):
                continue
            if sharing:
                first = sharing[0].network
                pairs = zip(network.conv[0].model.parameters(), first.conv[0].model.parameters())
                if network.input_scale != first.input_scale or not all(torch.equal(mine, theirs) for mine, theirs in pairs):
                    continue
            sharing.append(model)
        return sharing

    def readings(self, observation):
        """Every model's road, and with `mirror` also its road on the mirror image: shape (readings, points, 2).

        The models that share a DINOv2 come first, then the others.
        """
        readings = []
        if self.sharing:
            readings.append(self._dino_readings(observation))
        if self.others:
            readings.append(self._own_readings(observation))
        return np.concatenate(readings)

    def _own_readings(self, observation):
        """As readings, for the models that read their frames on their own."""
        if not self.mirror:
            return np.stack([model.points(observation)[0] for model in self.others])
        # The frame and its mirror image in one batch; the mirror image's road, mirrored back, changes lateral sign.
        pair = np.stack([observation, observation[..., ::-1]])
        readings = []
        for model in self.others:
            straight, mirrored = model.points(pair)
            mirrored[:, 0] *= -1
            readings += [straight, mirrored]
        return np.stack(readings)

    @torch.inference_mode()
    def _dino_readings(self, observation):
        """As readings, for the models that share a DINOv2. Each model runs only the layers after DINOv2."""
        stacks = [observation, observation[..., ::-1]] if self.mirror else [observation]
        keys = self._keep_features(stacks)
        maps = torch.stack([torch.cat([self.features[key] for key in stack_keys]) for stack_keys in keys])
        readings = []
        for model in self.sharing:
            network = model.network
            output = network.head(network.conv[1:](maps).flatten(1))
            points = output.reshape(-1, len(LOOKAHEADS), 2).cpu().numpy() * POINT_SCALE
            if self.mirror:
                # The mirror image's road, mirrored back, changes lateral sign.
                points[1, :, 0] *= -1
            readings += list(points)
        return np.stack(readings)

    def _keep_features(self, stacks):
        """The keys of each stack's frames, once every frame's DINOv2 features are in self.features.

        The frames not seen before, from all the stacks, go through DINOv2 in one batch.
        """
        keys, new = [], {}
        for stack in stacks:
            frames = np.ascontiguousarray(stack).reshape(-1, 3, *stack.shape[-2:])
            keys.append([frame.tobytes() for frame in frames])
            for frame, key in zip(frames, keys[-1]):
                if key not in self.features:
                    new[key] = frame
        if new:
            backbone = self.sharing[0].network
            device = backbone.conv[1].weight.device
            images = torch.as_tensor(np.stack(list(new.values())), device=device).float() / 255
            computed = backbone.conv[0].per_frame(backbone.scale(images))
            for key, feature in zip(new, computed):
                self.features[key] = feature
        for stack_keys in keys:
            for key in stack_keys:
                self.features.move_to_end(key)
        while len(self.features) > FEATURE_CACHE:
            self.features.popitem(last=False)
        return keys

    def points(self, observation):
        """The road read: the mean of the readings, in metres."""
        return self.readings(observation).mean(axis=0)

    def state(self, observation, speed):
        """The teacher's state (geometry.geometry_state's layout) with the read road and a given speed."""
        points = self.points(observation)
        return np.concatenate([points.ravel() / POINT_SCALE, [speed / SPEED_SCALE]]).astype(np.float32)


class Pipeline:
    """The whole pipeline as a controller: frames -> RoadReader -> the teacher's action.

    The teacher's speed is the constant `speed` (m/s), or with `odometry` what that odometry reads from the same
    frames. The road models and the odometry read frames of the size they were trained on: larger frames, from a
    larger render or another game, are shrunk to it by area averaging, as the environment shrinks its render.
    """

    def __init__(self, road_models, teacher, mirror=False, odometry=None, speed=None, device=None):
        if (odometry is None) == (speed is None):
            raise ValueError('give the teacher a constant speed or an odometry, not both and not neither')
        self.reader = RoadReader(road_models, mirror, device)
        self.config = self.reader.config
        device = self.config['network']['device']
        self.device = device
        saved = torch.load(teacher, map_location='cpu', weights_only=True)
        self.teacher = PolicyOnly(configure(saved['config'], device), saved['online'])
        self.odometry = None if odometry is None else load_odometry(odometry, device)
        self.speed = speed
        self.road_size = (self.config['source']['width'], self.config['source']['height'])

    def read_speed(self, observation):
        if self.odometry is None:
            return self.speed
        if observation.shape[-1] != self.odometry.frame_size[0]:
            observation = shrink_observation(observation, *self.odometry.frame_size)
        return float(self.odometry.motion(torch.as_tensor(observation[None], device=self.device))[0, 3])

    def action(self, observation):
        speed = self.read_speed(observation)
        if observation.shape[-1] != self.road_size[0]:
            observation = shrink_observation(observation, *self.road_size)
        return self.teacher.action(self.reader.state(observation, speed))
