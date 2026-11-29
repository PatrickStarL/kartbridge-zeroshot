"""SuperTuxKart environment for BTR, mirroring Wii-RL's Mario Kart Wii setup.

Wii-RL reference (DolphinScript.py):
  - 60 fps game, frameskip 4  -> one decision every 1/15 s
  - grayscale 140x75, framestack 4 (uint8)
  - +1 per checkpoint (10 per lap), finish reward (13 - position) / 2,
    -1 and terminal after 700 game frames (11.7 s) without a new checkpoint
  - accelerate always held

Differences (documented on purpose):
  - one STK step of 1/15 s and one rendered frame per decision (Wii-RL max-pools the last 2 of 4 frames;
    pooling only matters for Atari-style flicker)
  - 20 actions shared with Mario Kart (steer 5 x drift x item) instead of Wii-RL's 40 (no wheelie/trick button)
  - no savestates: every episode starts from the grid after skipping the intro/countdown
"""
import multiprocessing as mp
import os
import random

import cv2
import gymnasium as gym
import numpy as np

STEER_VALUES = [-1.0, -0.4, 0.0, 0.4, 1.0]   # same as Wii-RL StickX; STK steer > 0 turns right
N_ACTIONS = len(STEER_VALUES) * 2 * 2        # steer x drift x fire

OBS_W, OBS_H = 140, 75
FRAMESTACK = 4
DA_W, DA_H = 266, 140   # RGB size sent to Depth Anything in obs="rgb_da" (multiples of 14); see depth_da.py


def decode_action(a):
    """action index -> (steer, drift, fire). Order: steer-major, then drift, then fire.
    A continuous action (steer in [-1, 1], drift, fire) as a tuple / list / array is passed through (PPO)."""
    nofire = os.environ.get("KB_NO_FIRE", "0") == "1"     # item button disabled: fire is always False
    if isinstance(a, (tuple, list, np.ndarray)) and np.ndim(a) == 1:
        return float(np.clip(a[0], -1, 1)), bool(a[1] > 0.5), bool(a[2] > 0.5) and not nofire
    a = int(a)
    assert 0 <= a < N_ACTIONS
    return STEER_VALUES[a // 4], bool((a // 2) % 2), bool(a % 2) and not nofire


def gray_obs(image):
    g = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (OBS_W, OBS_H), interpolation=cv2.INTER_AREA)


def depth_obs(depth):
    """Raw GL z-buffer -> per-frame normalized inverse depth in uint8 (near = bright, sky = 0).

    For a perspective projection the window depth w is affine in 1/z, and (1 - w) is proportional to
    1/z when the far plane is far away, so (1 - w) / max(1 - w) is normalized inverse depth.
    This matches the README plan of feeding Depth Anything's relative inverse depth, normalized per frame.
    """
    inv = 1.0 - np.asarray(depth, dtype=np.float32)
    inv = cv2.resize(inv, (OBS_W, OBS_H), interpolation=cv2.INTER_AREA)
    m = inv.max()
    if m > 1e-6:
        inv = inv / m
    return (np.clip(inv, 0, 1) * 255).astype(np.uint8)


class STKRaceEnv:
    """One SuperTuxKart race. pystk2 allows a single race per process, so use STKVecEnv for several."""

    def __init__(self, track="lighthouse", num_kart=1, difficulty=2, laps=3, reverse=False, obs="gray",
                 step_size=1 / 15, render_w=280, render_h=150, checkpoints_per_lap=10,
                 no_progress_s=700 / 60, max_episode_s=600, kart="tux", ai_driver=False, seed=None,
                 max_jump_m=15.0, track_pool=None, offroad_penalty=0.0, offroad_max_s=None, max_rescues=0,
                 rescue_offroad_s=6.0):
        """track_pool: list of track ids; if given, every reset drives a random one (track is ignored).
        offroad_penalty: reward subtracted per step while the game says the kart is off the driveline (is_on_road).
        offroad_max_s: end the episode with -1 after this many seconds continuously off the road (None = never).
        max_rescues: eval only. When the kart is stuck (no checkpoint for no_progress_s, or rescue_offroad_s straight
        off the road), the game's own rescue puts it back on the road, up to this many times; the next time the race
        ends as before. 0 (default) = no rescues, the training behaviour."""
        import pystk2
        self.pystk2 = pystk2
        self.track, self.num_kart, self.difficulty, self.laps = track, num_kart, difficulty, laps
        self.reverse, self.obs_mode, self.step_size = reverse, obs, step_size
        self.checkpoints_per_lap = checkpoints_per_lap
        self.no_progress_steps = int(round(no_progress_s / step_size))
        self.max_steps = int(round(max_episode_s / step_size))
        self.kart, self.ai_driver = kart, ai_driver
        self.max_jump_m = max_jump_m
        self.rng = random.Random(seed)
        self.track_pool = list(track_pool) if track_pool else None
        self.offroad_penalty = float(offroad_penalty)
        self.offroad_max_steps = int(round(offroad_max_s / step_size)) if offroad_max_s else None
        self.max_rescues = int(max_rescues)
        self.rescue_offroad_steps = int(round(rescue_offroad_s / step_size))
        self.speed_cap = float(os.environ.get("KB_SPEED_CAP", 0))   # m/s; 0 = no cap (top speed is ~23)
        r = os.environ.get("KB_SPEED_CAP_RANGE", "")           # training: a new cap each episode, uniform in [lo, hi]
        self.speed_cap_range = tuple(float(x) for x in r.split(",")) if r else None

        cfg = pystk2.GraphicsConfig.ld()
        cfg.screen_width, cfg.screen_height = render_w, render_h
        cfg.display = False   # display=True draws to a window every step and caps at ~60 steps/s
        pystk2.init(cfg)

        self.race = None
        self.state = pystk2.WorldState()
        self.track_info = pystk2.Track()
        if obs == "rgb_da":   # raw RGB for depth_da.py: latest frame only, the depth wrapper keeps the stack
            self.frames = np.zeros((1, DA_H, DA_W, 3), dtype=np.uint8)
        else:
            self.frames = np.zeros((FRAMESTACK, OBS_H, OBS_W), dtype=np.uint8)

    # ------------------------------------------------------------------ helpers
    def _new_race(self):
        p = self.pystk2
        if self.race is not None:
            self.race.stop()
            del self.race
        rc = p.RaceConfig(track=self.track, num_kart=self.num_kart, difficulty=self.difficulty, laps=self.laps,
                          reverse=self.reverse, step_size=self.step_size, overlay=False,
                          seed=self.rng.randrange(2 ** 31))
        rc.players[0].kart = self.kart
        rc.players[0].controller = (p.PlayerConfig.Controller.AI_CONTROL if self.ai_driver
                                    else p.PlayerConfig.Controller.PLAYER_CONTROL)
        self.race = p.Race(rc)
        self.race.start()

    def _kart(self):
        return self.state.karts[0]

    def _completion(self):
        """Race progress in laps (~0 at the start line, `laps` at the finish), like Mario Kart's RaceCompletion - 1."""
        return self.progress

    def _update_progress(self):
        """Integrate per-step changes of distance_down_track, ignoring teleport-like jumps.

        distance_down_track is the kart's projection onto the nearest track segment. Off-road near another part
        of the track it can jump by hundreds of metres, and the old completion = overall_distance / length then
        paid +1 per step for every checkpoint it skipped (seen in training: +9 in 20 s). A kart moves at most
        ~3 m per 1/15 s step, so any |delta| > max_jump_m is treated as a projection glitch (or a rescue
        teleport) and contributes no progress. Wrap-around at the line is handled first.
        """
        L = self.track_info.length
        d = self._kart().distance_down_track
        delta = d - self.last_d
        if delta > L / 2:
            delta -= L
        elif delta < -L / 2:
            delta += L
        self.last_d = d
        if abs(delta) > self.max_jump_m:
            self.jumps += 1
            return
        self.progress += delta / L

    def _frame(self):
        rd = self.race.render_data[0]
        if self.obs_mode == "gray":
            return gray_obs(rd.image)
        if self.obs_mode == "depth_gt":
            return depth_obs(rd.depth)
        if self.obs_mode == "rgb_da":
            return cv2.resize(np.asarray(rd.image), (DA_W, DA_H), interpolation=cv2.INTER_AREA)
        raise ValueError(self.obs_mode)

    def _rescue(self, c):
        """STK's rescue: the kart is lifted and set back on the road facing forward (~2 s animation, inputs
        ignored). Step through it, then restart the stuck / off-road clocks."""
        p = self.pystk2
        self.race.step(p.Action(steer=0.0, acceleration=0.0, brake=False, drift=False, fire=False, nitro=False,
                                rescue=True))
        for _ in range(int(round(2.5 / self.step_size))):
            self.race.step(p.Action(steer=0.0, acceleration=0.0, brake=False, drift=False, fire=False, nitro=False,
                                    rescue=False))
        self.state.update()
        self.last_d = self._kart().distance_down_track   # no progress credit or loss for the move itself
        self.rescues += 1
        self.rescue_at.append((round(float(self.state.time), 1), round(float(c), 2)))
        self.steps_since_ckpt = 0
        self.off_steps = 0
        self._just_rescued = True

    _just_rescued = False

    # ------------------------------------------------------------------ gym-like API
    def reset(self):
        if self.track_pool:
            self.track = self.rng.choice(self.track_pool)
        if self.speed_cap_range:
            self.speed_cap = self.rng.uniform(*self.speed_cap_range)
        self._new_race()
        self.track_info.update()
        # skip track intro + ready/set countdown (inputs are ignored there anyway)
        go = (self.pystk2.WorldState.Phase.GO_PHASE, self.pystk2.WorldState.Phase.MUSIC_PHASE,
              self.pystk2.WorldState.Phase.RACE_PHASE)
        for _ in range(400):
            self.race.step()   # no-arg step: works for both player- and AI-controlled karts
            self.state.update()
            if self.state.phase in go:
                break
        else:
            raise RuntimeError("race never reached GO phase")

        # checkpoints at completion k / checkpoints_per_lap, k = 1 .. laps * checkpoints_per_lap
        n = self.laps * self.checkpoints_per_lap
        self.checkpoints = [(k + 1) / self.checkpoints_per_lap for k in range(n)] + [1e9]
        self.cur_ckpt = 0
        # karts start just behind the line: overall_distance is about -(a few metres), i.e. completion ~ -0.01
        L = self.track_info.length
        self.last_d = self._kart().distance_down_track
        o = self._kart().overall_distance
        self.progress = (o if o > -L / 2 else o + L) / L
        c = self._completion()
        while c > self.checkpoints[self.cur_ckpt]:
            self.cur_ckpt += 1

        self.steps = 0
        self.jumps = 0
        self.steps_since_ckpt = 0
        self.ep_return = 0.0
        self.off_steps = 0          # consecutive steps off the road
        self.off_total = 0
        self.rescues = 0
        self.rescue_at = []         # (race time s, laps completed) of each rescue
        f = self._frame()
        self.frames[:] = f
        return self.frames.copy()

    def step(self, action):
        p = self.pystk2
        steer, drift, fire = decode_action(action)
        if self.ai_driver:   # built-in AI drives (sanity checks / teacher data); our action is ignored
            running = self.race.step()
        else:
            # speed cap (KB_SPEED_CAP, m/s, 0 = off): let go of the gas while at or above the cap
            acc = 0.0 if self.speed_cap > 0 and self._kart().speed >= self.speed_cap else 1.0
            running = self.race.step(p.Action(steer=steer, acceleration=acc, brake=False, drift=drift, fire=fire,
                                              nitro=False, rescue=False))
        self.state.update()
        k = self._kart()
        self.steps += 1
        self.steps_since_ckpt += 1

        reward, terminal, trun = 0.0, False, False
        self._update_progress()
        c = self._completion()
        if c > self.checkpoints[self.cur_ckpt]:
            reward += 1.0
            self.cur_ckpt += 1
            self.steps_since_ckpt = 0

        on_road = bool(k.is_on_road)
        self.off_steps = 0 if on_road else self.off_steps + 1
        self.off_total += 0 if on_road else 1
        offroad_end = False
        # Our own lap count (driveline progress) also ends the race. The game's count can miss a lap when the kart
        # crosses one of a track's check lines off the road (on generated tracks they only span the road), and the
        # race then ran on past 3 laps with no checkpoints left until the stuck rule ended it as a failure.
        finished = k.has_finished_race or k.finished_laps >= self.laps or c >= self.laps
        if finished:
            reward = (13 - k.position) / 2          # Wii-RL: replaces the checkpoint reward on the last step
            terminal = True
        elif not running:
            reward, terminal = -1.0, True           # race ended without us (Wii-RL: stage == 4)
        elif self.rescues < self.max_rescues and (self.steps_since_ckpt > self.no_progress_steps
                                                  or self.off_steps >= self.rescue_offroad_steps):
            self._rescue(c)                         # eval only: put the kart back on the road, race goes on
        elif self.steps_since_ckpt > self.no_progress_steps:
            reward, terminal = -1.0, True           # stuck / wrong way
        elif self.offroad_max_steps and self.off_steps >= self.offroad_max_steps:
            reward, terminal, offroad_end = -1.0, True, True   # too long off the road
        else:
            if not on_road:
                reward -= self.offroad_penalty      # small cost per step on the grass
            if self.steps >= self.max_steps:
                trun = True

        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = self._frame()
        self.ep_return += reward
        info = {"on_road": on_road, "track": self.track, "rescued": self._just_rescued}
        self._just_rescued = False
        if terminal or trun:
            info["episode"] = dict(ret=self.ep_return, steps=self.steps, completion=min(c, float(self.laps)), ckpts=self.cur_ckpt,
                                   finished=bool(finished), position=int(k.position),
                                   race_time=float(self.state.time), stuck=bool(reward == -1.0 and not offroad_end),
                                   jumps=self.jumps, offroad_end=offroad_end, offroad_frac=self.off_total / self.steps,
                                   track=self.track, rescues=self.rescues, rescue_at=list(self.rescue_at))
        return self.frames.copy(), reward, terminal, trun, info

    def close(self):
        if self.race is not None:
            self.race.stop()
            self.race = None


# ---------------------------------------------------------------------- vectorized
def _worker(remote, env_kwargs):
    try:
        env = STKRaceEnv(**env_kwargs)
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                remote.send(env.reset())
            elif cmd == "step":
                obs, r, d, t, info = env.step(data)
                final = None
                if d or t:
                    final = obs
                    obs = env.reset()
                remote.send((obs, r, d, t, info, final))
            elif cmd == "close":
                break
    except Exception as e:  # report instead of hanging the learner
        import traceback
        remote.send(("__error__", traceback.format_exc()))
        raise e
    finally:
        os._exit(0)  # pystk2.clean() segfaults at exit; skip it


class STKVecEnv:
    """Same interface as Wii-RL's DolphinEnv (reset / step_async / step_wait with Ignore/First/final_observation).

    Episodes auto-reset inside the worker: on done/trun the returned state is already the first state of the
    next episode, and the terminal state is in info["final_observation"]. This is what BTR's PER expects
    (it only stores n_state's last frame for terminal transitions, and starts a fresh stack after them).
    """

    def __init__(self, num_envs, seed=0, **env_kwargs):
        self.num_envs = num_envs
        self.action_space = [gym.spaces.Discrete(N_ACTIONS) for _ in range(num_envs)]
        self.observation_space = gym.spaces.Box(0, 255, (FRAMESTACK, OBS_H, OBS_W), np.uint8)
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for i in range(num_envs):
            parent, child = ctx.Pipe()
            kw = dict(env_kwargs, seed=seed * 1000 + i)
            if str(kw.get("track", "")).startswith("@"):  # @file: every episode of every env drives a random track
                kw["track_pool"] = [l.strip() for l in open(kw["track"][1:]) if l.strip()]
                kw["track"] = kw["track_pool"][0]
            elif "," in str(kw.get("track", "")):        # multi-track: env i drives tracks[i % n] for the whole run
                ts = kw["track"].split(",")
                kw["track"] = ts[i % len(ts)]
            p = ctx.Process(target=_worker, args=(child, kw), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)

    def _recv(self, remote):
        out = remote.recv()
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], str) and out[0] == "__error__":
            raise RuntimeError("STK worker crashed:\n" + out[1])
        return out

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        states = np.stack([self._recv(r) for r in self.remotes])
        return states, [{} for _ in range(self.num_envs)]

    def step_async(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", tuple(float(x) for x in a) if np.ndim(a) == 1 else int(a)))

    def step_wait(self):
        outs = [self._recv(r) for r in self.remotes]
        states = np.stack([o[0] for o in outs])
        rewards = np.array([o[1] for o in outs], dtype=np.float32)
        dones = np.array([o[2] for o in outs], dtype=np.bool_)
        truns = np.array([o[3] for o in outs], dtype=np.bool_)
        final = np.stack([o[5] if o[5] is not None else np.zeros_like(states[0]) for o in outs])
        infos = {"final_observation": final,
                 "Ignore": np.zeros(self.num_envs, dtype=bool),
                 "First": np.zeros(self.num_envs, dtype=bool),
                 "episode": [o[4].get("episode") for o in outs],
                 "on_road": np.array([o[4].get("on_road", True) for o in outs], dtype=bool)}
        return states, rewards, dones, truns, infos

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
