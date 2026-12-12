"""Single-process STK RGB environment; privileged state is confined to info/reward."""
from collections import deque
import os
from pathlib import Path
import tempfile
import time

import cv2
import gymnasium as gym
import numpy as np

from .geometry import GEOMETRY_SIZE, center_offset, centerline, centerline_pose, geometry_state, to_kart_frame

# Metres per move when a start is placed on the track. The simulator finds the kart's road sector by
# searching near the previous one: a single jump of 25 m lost it for the rest of the race on snowtuxpeak.
PLACEMENT_HOP = 5.
# Metres above the centerline nodes at which the kart is put down; the simulator drops it onto the ground
# below. The road surface can lie above the nodes (0.5 m on zengarden), and a kart inside it loses its sector.
PLACEMENT_LIFT = 1.5
# Simulator steps a kart gets to drive from the grid over the start line before a placed start is refused. The
# longest drive seen is 180 steps (sand-road-way), where the grid lies off the road.
GRID_STEPS = 1000
# Opponents (config `opponents`, or a condition's): AI karts put on the road ahead of ours, so that frames show
# traffic as another game's races do. Placed karts start between these distances ahead, in metres, anywhere across
# this share of the half-width of the road and at a speed in this range, m/s. Every OPPONENT_CHECK decisions an
# opponent that fell out of OPPONENT_RANGE (metres ahead along our kart's heading) is put ahead again.
OPPONENT_AHEAD = (5., 40.)
OPPONENT_LATERAL_SHARE = 0.7
OPPONENT_SPEED = (6., 14.)
OPPONENT_RANGE = (-5., 80.)
OPPONENT_CHECK = 10
# The opponents' karts: the stock karts that training may see, all but HELDOUT_STOCK of
# tools/setup/physics_variants.py, so that the held-out looks stay unseen.
OPPONENT_KARTS = ('adiumy', 'amanda', 'beastie', 'emule', 'gavroche', 'gnu', 'hexley', 'nolok', 'puffy',
                  'sara_the_racer', 'sara_the_wizard', 'suzanne', 'tux', 'wilber')


def controls(config):
    """The actions as (steer, acceleration, brake): every steering level at full throttle, never the brake.
    Action i is controls(config)[i]."""
    return [(steer, 1., False) for steer in config['steering']]


class PlacementError(RuntimeError):
    """The kart could not be put on the road at the requested lap fraction."""


# Start fractions drawn in a row before a track is given up: a track can refuse every placed start.
PLACEMENT_DRAWS = 30


class ProgressReward:
    """Guard initialization and discontinuities before calculating signed progress."""

    def __init__(self, length, step_size, stall_seconds, laps=1, stall_progress_m=0.5, reward_config=None,
                 offroad_seconds=None, progress_laps=None):
        self.length = length
        self.step_size = step_size
        self.stall_seconds = stall_seconds
        self.laps = laps
        self.stall_progress_m = stall_progress_m
        self.previous = None
        self.progress = 0.0
        self.best = 0.0
        self.last_advance = 0.0
        self.advance_mark = 0.0
        self.reward_config = reward_config or dict(progress_scale=1., time=-.0001, success=1., failure=-1.)
        self.offroad_seconds = offroad_seconds
        self.offroad_since = None
        self.progress_laps = progress_laps

    def update(self, state, running=True):
        components = dict(progress=0.0, time=0.0, success=0.0, failure=0.0, offroad=0.0, center=0.0)
        delta = 0.0
        displacement = 0.0
        threshold = 5.0
        progress_outlier = False
        reason = None
        valid = self.previous is not None and state['lap'] >= 0
        if state['lap'] >= 0 and self.previous is None:
            self.previous = state
            self.last_advance = state['sim_time']
        elif valid:
            delta = state['raw_distance'] - self.previous['raw_distance']
            displacement = float(np.linalg.norm(np.subtract(state['position'], self.previous['position'])))
            threshold = max(5.0, 3 * max(abs(state['speed']), abs(self.previous['speed'])) * self.step_size)
            if displacement > threshold:
                reason = 'teleport'
            elif abs(delta) > threshold:
                # Track-sector projection can catch up while the kart moves continuously.
                # Discard this measurement transition; actual position jumps still end the episode.
                progress_outlier = True
            else:
                self.progress += delta / self.length
                per_metre = self.reward_config.get('progress_per_metre')
                if per_metre is None:
                    components['progress'] = self.reward_config['progress_scale'] * float(
                        np.clip(delta / self.length, -0.02, 0.02))
                else:
                    # The same stretch of road is worth the same on every track, whatever the lap length.
                    components['progress'] = per_metre * delta
                if self.reward_config.get('on_road_only', False) and not state['is_on_road'] and delta > 0:
                    components['progress'] = 0.0
                self.best = max(self.best, self.progress)
                # Millimetre-scale physics/projection jitter must not keep a stopped episode alive.
                if (self.best - self.advance_mark) * self.length >= self.stall_progress_m:
                    self.advance_mark = self.best
                    self.last_advance = state['sim_time']
            components['time'] = self.reward_config['time']
            if 'center_ratio' in state:
                # Progress alone pays the same anywhere on the road. This asks for the middle: nothing on
                # the centerline, the full rate at the edge of the road and beyond.
                components['center'] = -self.reward_config['center'] * min(state['center_ratio'], 1.)
            if not state.get('is_on_road', True):
                components['offroad'] = self.reward_config.get('offroad', 0.0)
                if self.offroad_since is None:
                    self.offroad_since = state['sim_time']
            else:
                self.offroad_since = None
            self.previous = state
            if reason is None and state['finished'] and state['lap'] >= self.laps:
                reason = 'completed'
            if reason is None and self.progress_laps is not None and self.progress >= self.progress_laps:
                reason = 'completed'
            if reason is None and state['sim_time'] - self.last_advance >= self.stall_seconds:
                reason = 'stalled'
            if (reason is None and self.offroad_seconds is not None and self.offroad_since is not None
                    and state['sim_time'] - self.offroad_since >= self.offroad_seconds):
                reason = 'offroad'
        elif self.previous is not None:
            reason = 'invalid_progress'
        if reason is None and not running:
            reason = 'engine_ended'
        if reason == 'completed':
            components['success'] = self.reward_config['success']
        elif reason is not None:
            components['failure'] = self.reward_config['failure']
        return sum(components.values()), reason is not None, {
            'valid_transition': valid and (not progress_outlier or reason == 'completed'),
            'progress': self.progress,
            'highest_progress': self.best,
            'raw_delta_m': delta,
            'displacement_m': displacement,
            'jump_threshold_m': threshold,
            'progress_outlier': progress_outlier,
            'reward_components': components,
            'end_reason': reason,
        }


def draw_condition(config, rng):
    """The kart, the action delay and the number of opponents of one episode.

    With `conditions` in the config (a list of {weight, karts, action_delay, opponents}), one condition is drawn by
    weight; the contract's online methods use the shares of its dataset this way (configs/contract/dataset.json).
    Without it the config itself is the one condition. Within a condition, `karts` (a list) gives one kart per
    episode, else the config's `kart`; a list as `action_delay` gives one of those delays.
    """
    condition = config
    conditions = config.get('conditions')
    if conditions:
        weights = np.asarray([choice['weight'] for choice in conditions], dtype=np.float64)
        condition = conditions[int(rng.choice(len(conditions), p=weights / weights.sum()))]
    kart = config['kart']
    if condition.get('karts'):
        kart = condition['karts'][int(rng.integers(len(condition['karts'])))]
    delays = condition.get('action_delay', 0)
    delay = int(delays[int(rng.integers(len(delays)))] if isinstance(delays, list) else delays)
    return kart, delay, int(condition.get('opponents', 0))


class SourceEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(self, config):
        import pystk2  # Linux-only; importing the package/network on Windows remains possible.

        self.stk = pystk2
        self.config = config
        root = Path(config['asset_root']).resolve()
        if not (root / 'data/stk_config.xml').is_file():
            raise FileNotFoundError(f'STK assets missing: {root}/data/stk_config.xml')
        os.environ['SUPERTUXKART_DATADIR'] = str(root)
        # The game writes its config, log and shader cache here. Every process gets its own folder: a run
        # segfaulted seconds after a second simulator started on the same machine with a shared one.
        self.scratch = tempfile.TemporaryDirectory(prefix='stk_')
        os.environ['XDG_CONFIG_HOME'] = str(Path(self.scratch.name) / 'config')
        os.environ['XDG_CACHE_HOME'] = str(Path(self.scratch.name) / 'cache')
        # observation: geometry gives a teacher the privileged state vector of geometry_state and renders nothing.
        self.reads_geometry = config.get('observation') == 'geometry'
        if self.reads_geometry:
            graphics = pystk2.GraphicsConfig.none()
        else:
            graphics = pystk2.GraphicsConfig.ld()
            graphics.screen_width = config['render_width']
            graphics.screen_height = config['render_height']
            graphics.render, graphics.display = True, False
        pystk2.init(graphics)
        self.action_space = gym.spaces.Discrete(len(controls(config)))
        if self.reads_geometry:
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (GEOMETRY_SIZE,), dtype=np.float32)
        else:
            self.observation_space = gym.spaces.Box(
                0, 255, (3 * config['history'], config['height'], config['width']), dtype=np.uint8
            )
        self.frames = deque(maxlen=config['history'])
        self.race = None
        self.world = pystk2.WorldState()
        self.track = pystk2.Track()
        self.episode = 0
        self.seed_value = 831
        self.done = True
        self.kart_name, self.delay, self.opponents = config['kart'], 0, 0
        self.pending = deque()

    def _read(self):
        self.world.update()
        kart = self.world.karts[0]
        if not self.reads_geometry:
            self.rgb = np.array(self.race.render_data[0].image, copy=True)
            if self.rgb.shape != (self.config['render_height'], self.config['render_width'], 3):
                raise RuntimeError(f'Unexpected RGB shape: {self.rgb.shape}')
        state = {
            'episode_id': self.episode,
            'decision_id': self.steps,
            'render_frame_id': self.steps,
            'sim_time': self.steps * self.config['step_size'],
            'race_time': float(self.world.time),
            'phase': str(self.world.phase),
            'raw_distance': float(kart.overall_distance),
            'raw_progress': float(kart.overall_distance) / self.track_length,
            'lap': int(kart.finished_laps),
            'finished': bool(kart.has_finished_race),
            'is_on_road': bool(kart.is_on_road),
            'speed': float(kart.speed),
            # What a banana left on the kart: BOMB, ANVIL or PARACHUTE, else NOTHING. For the logs only.
            'attachment': kart.attachment.type.name,
            'position': np.asarray(kart.location).tolist(),
            'front': np.asarray(kart.front).tolist(),
            'track_length': self.track_length,
            'controller': self.controller,
            'track': self.race.config.track,
            'laps': self.race.config.laps,
            'kart': self.kart_name,
            'action_delay': self.delay,
            'opponents': self.opponents,
        }
        if not np.isfinite([state['raw_distance'], state['speed'], *state['position']]).all():
            raise RuntimeError('Nonfinite STK state')
        return state

    def _frame(self):
        return cv2.resize(self.rgb, (self.config['width'], self.config['height']),
                          interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()

    def camera_frame(self):
        """The depth buffer and the camera's view and projection matrices of the frame last read.

        The depth is STK's own buffer; the camera needs the pystk2 patch (pystk_cpp/state.cpp, PyPlayer::update).
        Without it the game exposes no camera, and a collection that writes masks stops here instead of writing masks
        from a projection it made up.
        """
        render = self.race.render_data[0]
        depth = getattr(render, 'depth', None)
        players = getattr(self.world, 'players', None)
        camera = getattr(players[0], 'camera', None) if players else None
        if depth is None or camera is None:
            raise RuntimeError('no depth buffer or camera: mask labels need pystk2 with the camera patch '
                               '(tools/setup/build_pystk2_camera.sh, then uv run --no-sync), or collect with '
                               '--without-masks')
        return (np.asarray(depth, dtype=np.float64), np.asarray(camera.view, dtype=np.float64),
                np.asarray(camera.projection, dtype=np.float64))

    def seg_segments(self):
        """The centerline segments of the track being raced, read once per track."""
        if getattr(self, '_segments_track', None) != self.race.config.track:
            from .seg_labels import segments
            self.track.update()
            self._segments = segments(self.track)
            self._segments_track = self.race.config.track
        return self._segments

    def _advance(self, control):
        """One simulator step while the kart is being placed; a kart that STK's AI drives takes no control."""
        return self.race.step() if self.controller == 'ai' else self.race.step(control)

    def _place(self, fraction):
        """Move the kart along the centerline to a lap fraction, at rest and facing down the road."""
        idle = self.stk.Action()
        # Track distance counts from the start line, and the grid is behind it.
        self.world.update()
        for _ in range(GRID_STEPS):
            if self.world.karts[0].finished_laps >= 0:
                break
            self._advance(self.stk.Action(acceleration=1.))
            self.world.update()
        else:
            # Driving straight, some karts pass beside the line of a grid that lies off the road and never cross it.
            raise PlacementError(f'{self.track_name}: {self.kart_name} did not cross the start line from the grid')
        target = fraction * self.track_length
        for distance in np.append(np.arange(PLACEMENT_HOP, target, PLACEMENT_HOP), target):
            position, yaw = centerline_pose(self.track, distance)
            position[1] += PLACEMENT_LIFT
            rotation = [0., float(np.sin(yaw / 2)), 0., float(np.cos(yaw / 2))]
            self.world.set_kart_location(0, position.tolist(), rotation, 0.)
            self._advance(idle)
        # The camera needs about half a second to settle behind the kart.
        for _ in range(5):
            self._advance(idle)
        self.world.update()
        kart = self.world.karts[0]
        # The centerline nodes are not always a place where a kart can stand: under a ceiling or beside a
        # ramp the kart ends up off the road or loses its sector. Such a start is refused, not repaired.
        if abs(kart.overall_distance - target) > PLACEMENT_HOP or not kart.is_on_road:
            raise PlacementError(f'{self.track_name}: no start at lap fraction {fraction:.3f} '
                                 f'(wanted {target:.1f} m, read {kart.overall_distance:.1f} m, '
                                 f'on road: {kart.is_on_road})')

    def _place_opponents(self, everyone):
        """Put the AI karts on the road ahead of ours, facing down it and moving; they drive on by themselves. With
        `everyone` false, only those that fell behind or got too far ahead (OPPONENT_RANGE) are put ahead again."""
        # Ours is the first player, so the first kart; the opponents follow it.
        kart = self.world.karts[0]
        location = np.asarray(kart.location)[[0, 2]]
        heading_point = np.asarray(kart.front)[[0, 2]]
        distances, _, widths = centerline(self.track)
        for opponent in self.world.karts[1:]:
            if not everyone:
                ahead = to_kart_frame([np.asarray(opponent.location)[[0, 2]]], location, heading_point)[0, 1]
                if OPPONENT_RANGE[0] <= ahead <= OPPONENT_RANGE[1]:
                    continue
            along = (float(kart.overall_distance) + self.np_random.uniform(*OPPONENT_AHEAD)) % self.track_length
            position, yaw = centerline_pose(self.track, along)
            half_width = float(np.interp(along, distances, widths)) / 2
            lateral = self.np_random.uniform(-OPPONENT_LATERAL_SHARE, OPPONENT_LATERAL_SHARE) * half_width
            # (cos yaw, -sin yaw) points to the right of the road direction, as in relocate.
            position[0] += lateral * np.cos(yaw)
            position[2] -= lateral * np.sin(yaw)
            position[1] += PLACEMENT_LIFT
            self.world.set_kart_location(opponent.id, position.tolist(),
                                         [0., float(np.sin(yaw / 2)), 0., float(np.cos(yaw / 2))],
                                         float(self.np_random.uniform(*OPPONENT_SPEED)))

    def relocate(self, distance, lateral=0., heading=0., speed=0.):
        """Within the running race, carry the kart forward along the centerline to an overall track distance, put it
        `lateral` metres to the right of the centerline there, turned `heading` radians from the road and moving at
        `speed` m/s, and begin a new episode from there: the frame history and the scoring start again, as after a
        placed start. For data collection: frames of the kart off the line and facing away from the road, which
        driving rarely gives. Raises PlacementError when the kart does not land within reach of that distance.
        """
        idle = self.stk.Action()
        self.world.update()
        here = float(self.world.karts[0].overall_distance)
        for along in np.arange(here + PLACEMENT_HOP, distance, PLACEMENT_HOP):
            position, yaw = centerline_pose(self.track, along % self.track_length)
            position[1] += PLACEMENT_LIFT
            self.world.set_kart_location(0, position.tolist(), [0., float(np.sin(yaw / 2)), 0., float(np.cos(yaw / 2))], 0.)
            self._advance(idle)
        position, yaw = centerline_pose(self.track, distance % self.track_length)
        # (cos yaw, -sin yaw) points to the right of the road direction (sin yaw, cos yaw) in the xz plane.
        position[0] += lateral * np.cos(yaw)
        position[2] -= lateral * np.sin(yaw)
        position[1] += PLACEMENT_LIFT
        turned = yaw + heading
        self.world.set_kart_location(0, position.tolist(), [0., float(np.sin(turned / 2)), 0., float(np.cos(turned / 2))],
                                     float(speed))
        # The camera needs about half a second to settle behind the kart; the kart keeps driving meanwhile.
        throttle = self.stk.Action(acceleration=1.)
        for _ in range(5):
            self._advance(throttle)
        self.world.update()
        landed = float(self.world.karts[0].overall_distance)
        if not distance - PLACEMENT_HOP <= landed <= distance + PLACEMENT_HOP + speed:
            raise PlacementError(f'{self.track_name}: no relocation to {distance:.1f} m (read {landed:.1f} m)')
        self.steps = 0
        self.scoring_start = 0
        self.episode += 1
        self.done = False
        self.reward_state = ProgressReward(self.track_length, self.config['step_size'], self.config['stall_seconds'],
                                           self.race.config.laps, self.config['stall_progress_m'],
                                           self.config.get('reward'), self.config.get('offroad_seconds'),
                                           progress_laps=1.)
        state = self._read()
        state.update(valid_transition=False, progress=0.0, highest_progress=0.0, end_reason=None)
        self.frames.clear()
        frame = self._frame()
        self.frames.extend(frame.copy() for _ in range(self.config['history']))
        return np.concatenate(self.frames), state

    def reset(self, *, seed=None, options=None):
        """options: track, laps, controller, and start_fraction to begin at that lap fraction instead of the grid.

        A start_fraction that the track cannot provide raises PlacementError; reset again with another one. The
        episode's kart, action delay and opponents are drawn from the reset's seed (draw_condition).
        """
        super().reset(seed=seed)
        if seed is not None:
            self.seed_value = seed
        options = options or {}
        if self.race is not None:
            self.race.stop()
            self.race = None
        self.controller = options.get('controller', 'player')
        self.track_name = options.get('track', self.config['track'])
        start_fraction = options.get('start_fraction')
        self.kart_name, self.delay, self.opponents = draw_condition(self.config, self.np_random)
        # A placed start is scored on one lap of progress from where it begins, as in the evaluation,
        # so the engine gets a second lap for room.
        laps = options.get('laps', 1 if start_fraction is None else 2)
        race_config = self.stk.RaceConfig(
            track=self.track_name, seed=self.seed_value,
            num_kart=1 + self.opponents, laps=laps, step_size=self.config['step_size'],
            difficulty=self.config['difficulty'], overlay=False,
        )
        player = race_config.players[0]
        # A steering response that lags: each control reaches the kart `delay` decisions after it is chosen, and the
        # first ones of an episode drive straight at full throttle.
        self.pending = deque(self.stk.Action(steer=0., acceleration=1., brake=False) for _ in range(self.delay))
        player.kart = self.kart_name
        player.camera_mode = self.stk.PlayerConfig.CameraMode.ON
        player.controller = (self.stk.PlayerConfig.Controller.AI_CONTROL if self.controller == 'ai'
                             else self.stk.PlayerConfig.Controller.PLAYER_CONTROL)
        # Opponents join as AI players without a camera. Left to the game, the AI karts come before ours and the one
        # camera follows one of them.
        for _ in range(self.opponents):
            kart = OPPONENT_KARTS[int(self.np_random.integers(len(OPPONENT_KARTS)))]
            race_config.players.append(self.stk.PlayerConfig(
                kart=kart, controller=self.stk.PlayerConfig.Controller.AI_CONTROL,
                camera_mode=self.stk.PlayerConfig.CameraMode.OFF))
        self.race = self.stk.Race(race_config)
        self.race.start()
        if self.controller == 'ai':
            self.race.step()
        else:
            self.race.step(self.stk.Action())
        self.track.update()
        self.track_length = float(self.track.length)
        if not np.isfinite(self.track_length) or self.track_length <= 0:
            raise RuntimeError(f'Invalid track length: {self.track_length}')
        if start_fraction is not None:
            self._place(start_fraction)
        if self.opponents:
            self.world.update()
            self._place_opponents(everyone=True)
        self.steps = 0
        self.scoring_start = 0
        self.episode += 1
        self.done = False
        self.reward_state = ProgressReward(self.track_length, self.config['step_size'],
                                          self.config['stall_seconds'], race_config.laps,
                                          self.config['stall_progress_m'], self.config.get('reward'),
                                          self.config.get('offroad_seconds'),
                                          progress_laps=None if start_fraction is None else 1.)
        state = self._read()
        state.update(valid_transition=False, progress=0.0, highest_progress=0.0, end_reason=None)
        if self.reads_geometry:
            return geometry_state(self, state), state
        self.frames.clear()
        frame = self._frame()
        self.frames.extend(frame.copy() for _ in range(self.config['history']))
        return np.concatenate(self.frames), state

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid action ID: {action}')
        steer, acceleration, brake = controls(self.config)[int(action)]
        control = self.stk.Action(steer=steer, acceleration=acceleration, brake=brake)
        if self.delay:
            self.pending.append(control)
            control = self.pending.popleft()
        return self.step_raw(control, action_id=int(action))

    def step_raw(self, control, action_id=None):
        """One simulator step with a given control; policy actions use step()."""
        if self.done:
            raise RuntimeError('reset() is required after episode termination')
        start = time.perf_counter()
        running = self.race.step() if self.controller == 'ai' else self.race.step(control)
        stepped = time.perf_counter()
        self.steps += 1
        state = self._read()
        if self.opponents and self.steps % OPPONENT_CHECK == 0:
            self._place_opponents(everyone=False)
        if 'center' in (self.config.get('reward') or {}):
            state['center_ratio'] = center_offset(self, state)
        if self.reads_geometry:
            observation = geometry_state(self, state)
        else:
            self.frames.append(self._frame())
            observation = np.concatenate(self.frames)
        reward, terminated, details = self.reward_state.update(state, running)
        truncated = not terminated and self.steps - self.scoring_start >= self.config['horizon']
        if truncated:
            details['end_reason'] = 'time_limit'
        self.done = terminated or truncated
        applied = control if self.controller == 'player' else None
        state.update(details)
        state['action_id'] = action_id
        state['control'] = None if applied is None else {
            'steer': float(applied.steer), 'acceleration': float(applied.acceleration),
            'brake': bool(applied.brake), 'rescue': bool(applied.rescue)}
        state['timings'] = {'step_seconds': stepped - start,
                            'read_encode_seconds': time.perf_counter() - stepped}
        return observation, float(reward), bool(terminated), bool(truncated), state

    def render(self):
        return self.rgb.copy()

    def close(self):
        if self.race is not None:
            self.race.stop()
            self.race = None
        self.stk.clean()
