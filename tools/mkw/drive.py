#!/usr/bin/env python3
"""Drive Mario Kart Wii in Dolphin with the pipeline, or with a reference controller, and score one lap from each start.

Another game, not a stand-in: the frames are the game's own. Felk's Dolphin (the build Wii-RL uses, with a Python
scripting interface) runs tools/mkw/dolphin_script.py, which loads savestates and hands each frame and the race state
read from memory to this driver over TCP, one decision at a time. Two sets of savestates: Wii-RL's, of Luigi Circuit
(150cc, eleven CPU karts; --states MarioKartSaveStates), and one solo time trial per track at its countdown, made by
tools/mkw/states.py (--states TimeTrialStates).

The task is the one of STK as far as it carries over (docs/benchmark.md section 1): one decision per 0.1 s (6 frames at 60 Hz),
the five steering levels as the stick at full throttle (the A button held), and success is one lap of progress
from the handover. Progress is the game's race completion (one per lap), read from memory as the evaluation reads
STK's distance. A start is one savestate and one of the five perturbations of kartbridge.eval.evaluate; a savestate before
the race starts is run to the end of the countdown with the A button released, so that the handover is the start of
the race and the kart does not burn out. An episode ends with one lap of progress (completed), no new progress
for stall_seconds (stalled), the end of the race (race_over) or the horizon. With --race (for savestates with CPU
karts, or alone in a time trial) a start runs to the end of the three-lap race instead, and every kart's lap times
are kept, to compare ours with the game's CPU karts. Times are the game's frame counter at 60 Hz from the start of
the race (a decision is 6 or a few 7 frames, so decisions times 0.1 s run a little short).

The controllers read only the frames, as in STK: the pipeline (road models, odometry and teacher, as
kartbridge.pipeline.reader.Pipeline builds it), BTR on pixels, the minimap planner written for this game
(tools/mkw/minimap.py), or the references, random steering and driving straight. Frames are shrunk from Dolphin's
output to the road models' size with the area filter STK's frames go through. These are zero-shot: nothing of
Mario Kart Wii is used before the test (docs/mario_kart_wii.md section 5). The oracle, the teacher on the CPU karts'
route read from memory, is a diagnostic upper bound and is reported apart.

Dolphin runs on the Windows host of WSL (Dolphin.exe); its window opens on the desktop while it runs. Setting up
the folder that --mkw-root names: docs/mario_kart_wii.md section 3. On plain Linux, a native build of the same fork
runs instead (dolphin-emu in that folder, its settings in User/ beside it) on the display that DISPLAY names.

uv run python tools/mkw/drive.py --mkw-root $MKW_ROOT --states TimeTrialStates --controller pipeline \
    --teacher checkpoints/btr_geometry_teacher_seed831_600k.pt --road-model checkpoints/road_varied253_dinov2_seed83{1,2,3,4}.pt \
    --mirror --odometry checkpoints/odometry_pose253_shift_seed831.pt --output runs/eval/mkw/tracks_varied.json
"""
import argparse
from collections import deque
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import time

import cv2
import numpy as np
import torch

from kartbridge.env.geometry import POINT_SCALE, SPEED_SCALE
from kartbridge.eval.evaluate import PERTURBATIONS, STRAIGHT, summarize
from kartbridge.pipeline.reader import Pipeline
from kartbridge.rl.learner import PolicyOnly
from kartbridge.runtime import configure

FRAMES_PER_DECISION = 6
RACE_LAPS = 3
RESCUE_JUMP = 5000.      # units in one decision: the game carrying the kart back after a fall (driving is about 440)
TAIL_DECISIONS = 100     # the race state of this many last decisions is kept with each start (report.py end_kind)
# Race stages of Wii-RL's memory map: the race runs in RACING and ends in FINISHED.
RACING, FINISHED = 2, 4
SCRIPT = Path(__file__).with_name('dolphin_script.py')
# Under WSL, Dolphin.exe runs on the Windows host. On plain Linux, a native build of the same fork runs instead.
WSL = shutil.which('wslpath') is not None


def dolphin_path(path):
    """A path as Dolphin sees it: the Windows form under WSL, the absolute path itself on Linux."""
    if not WSL:
        return str(Path(path).resolve())
    return subprocess.run(['wslpath', '-w', str(Path(path).resolve())], capture_output=True, text=True,
                          check=True).stdout.strip()


class Dolphin:
    """One Dolphin driven over TCP by tools/mkw/dolphin_script.py: Dolphin.exe on the Windows host under WSL, or a
    native build (dolphin-emu, with User/ as its settings folder) on Linux.

    `instance` picks the copy of Dolphin, root/dolphin<instance>/ (Wii-RL's layout), so that two can run at once,
    each with its own settings, script and port; make another copy by copying dolphin0/.
    """

    def __init__(self, root, iso, port=26400, instance=0, timeout=120.):
        folder = Path(root) / f'dolphin{instance}'
        self.server = socket.create_server(('127.0.0.1', port))
        self.server.settimeout(timeout)
        self.pid, self.connection = None, None
        shutil.copy(SCRIPT, folder / 'kartbridge_dolphin.py')
        (folder / 'kartbridge_dolphin.json').write_text(json.dumps({'host': '127.0.0.1', 'port': port}))
        self.error_file = folder / 'kartbridge_dolphin_error.txt'
        self.error_file.unlink(missing_ok=True)
        command = ([str(folder / 'Dolphin.exe')] if WSL else
                   [str(folder / 'dolphin-emu'), '--user', str((folder / 'User').resolve())])
        command += ['--no-python-subinterpreters', '--script', dolphin_path(folder / 'kartbridge_dolphin.py'),
                    '--batch', f'--exec={dolphin_path(iso)}']
        self.process = subprocess.Popen(command, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.connection, _ = self.server.accept()
        except socket.timeout:
            self.close()
            raise RuntimeError(f'Dolphin did not connect within {timeout} s; see {self.error_file}')
        self.connection.settimeout(timeout)
        self.reader = self.connection.makefile('rb')
        self.pid = self._receive()[0]['pid']

    def _receive(self):
        head = self.reader.read(8)
        if len(head) < 8:
            detail = self.error_file.read_text() if self.error_file.exists() else 'no error file'
            raise RuntimeError(f'Dolphin closed the connection: {detail}')
        line_length, payload_length = struct.unpack('<II', head)
        state = json.loads(self.reader.read(line_length))
        payload = self.reader.read(payload_length)
        return state, payload

    def _ask(self, command):
        self.connection.sendall(json.dumps(command).encode() + b'\n')
        return self._receive()

    @staticmethod
    def _frame(state, payload):
        return np.frombuffer(payload, np.uint8).reshape(state['height'], state['width'], 3)

    def load(self, path):
        return self._ask({'cmd': 'load', 'path': dolphin_path(path)})[0]

    def save(self, path, timeout=60.):
        """Save a savestate and wait until it is on disk. Dolphin writes it in the background, through a temporary
        file, and only while the emulation runs on: a Dolphin ended at once leaves only the temporary file, and one
        that waits for the driver never finishes it. So the game runs on, with nothing pressed, until the file is
        written; the state saved is the one at the request."""
        path = Path(path)
        before = path.stat().st_mtime_ns if path.exists() else None
        state = self._ask({'cmd': 'save', 'path': dolphin_path(path)})[0]
        deadline = time.time() + timeout
        while not (path.exists() and path.stat().st_mtime_ns != before and path.stat().st_size > 0
                   and not list(path.parent.glob(path.name + '*.tmp'))):
            if time.time() > deadline:
                raise RuntimeError(f'Dolphin did not write {path} within {timeout} s')
            self._ask({'cmd': 'press', 'buttons': {}, 'frames': 2, 'release': 0})
        return state

    def step(self, stick, accelerate=True, frames=FRAMES_PER_DECISION):
        state, payload = self._ask({'cmd': 'step', 'stick': stick, 'a': accelerate, 'frames': frames})
        return state, self._frame(state, payload)

    def press(self, buttons, frames=4, release=20):
        """Hold controller fields (e.g. {'A': True} or {'StickY': -1}) for some drawn frames, then let go."""
        state, payload = self._ask({'cmd': 'press', 'buttons': buttons, 'frames': frames, 'release': release})
        return state, self._frame(state, payload)

    def settings(self, course=None, item_mode=None, player_type=None, race_player_type=None):
        """Race settings: in a menu, after a track is chosen, the course id, item mode and our kart's player type the
        race will load; in a race, our kart's player type in the race's own settings (dolphin_script.py)."""
        return self._ask({'cmd': 'settings', 'course': course, 'item_mode': item_mode, 'player_type': player_type,
                          'race_player_type': race_player_type})[0]

    def close(self):
        try:
            self.connection.sendall(b'{"cmd": "quit"}\n')
        except (AttributeError, OSError):
            pass
        # The interop process does not take Dolphin with it; end this Dolphin only. On Linux the process started here
        # is Dolphin itself.
        if not WSL:
            self.process.kill()
        elif self.pid is not None:
            subprocess.run(['taskkill.exe', '/F', '/PID', str(self.pid)], capture_output=True)
        self.process.wait(timeout=30)
        self.server.close()


def write_film(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (320, 180))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def shrink(frame, width, height):
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


def pipeline(args):
    """act(observation, state, frame) of the pipeline, the frames' size and the steering levels."""
    speed = None if args.odometry else args.speed
    driver = Pipeline(args.road_model, args.teacher, args.mirror, args.odometry, speed)
    source = driver.config['source']
    return (lambda observation, state=None, frame=None: driver.action(observation)), source['width'], \
        source['height'], source['history'], source['steering']


def pixel_policy(args):
    """act(observation, state, frame) of a BTR policy that reads the frames end to end (a checkpoint of
    kartbridge.rl.train, such as the branch's first baseline), its frames' size and its steering levels."""
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = configure(saved['config'])
    policy = PolicyOnly(config, saved['online'])
    source = config['source']
    return (lambda observation, state=None, frame=None: policy.action(observation)), source['width'], source['height'], \
        source['history'], source['steering']


def oracle(args, track):
    """act(observation, state, frame) of the teacher on the CPU karts' route ahead of our kart with the speed in
    memory (tools/mkw/route.py). Privileged at test time: a diagnostic upper bound for control, as STK's teacher on
    the true road is, never a zero-shot result. track() names the track of the savestate being run."""
    from tools.mkw.route import load_route, road_points
    saved = torch.load(args.teacher, map_location='cpu', weights_only=True)
    teacher = PolicyOnly(configure(saved['config']), saved['online'])
    routes = {}

    def act(observation, state, frame=None):
        name = track()
        if name not in routes:
            routes[name] = load_route(args.routes / f'{name}.npz')
        points = road_points(routes[name], state, args.scale, args.sign)
        speed = state['speed'] * 60. * args.scale
        return teacher.action(np.append(points.ravel() / POINT_SCALE, speed / SPEED_SCALE).astype(np.float32))
    return act


def write_trace(path, trace):
    """Every kart's race completion and position, and our rotation, after every step of one start
    (tools/mkw/route.py build reads the CPU karts' paths from it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, race_frame=np.array([s['race_frame'] for s in trace], dtype=np.int32),
                        completion=np.array([s['karts'] for s in trace], dtype=np.float32),
                        position=np.array([s['kart_positions'] for s in trace], dtype=np.float32),
                        rotation=np.array([s['rotation'] for s in trace], dtype=np.float32))


def note_laps(state, previous, times, begin):
    """Each kart's time, s from the start of the race, at the end of each lap it has finished; linear in between."""
    now = (state['race_frame'] - begin) / 60.
    for kart, (before, after) in enumerate(zip(previous, state['karts'])):
        for lap in range(RACE_LAPS):
            if times[kart][lap] is None and after >= lap + 2 > before:
                times[kart][lap] = round(now - 0.1 * (after - lap - 2) / max(after - before, 1e-6), 2)
    previous[:] = state['karts']


def run_start(dolphin, savestate, perturbation, act, size, history, steering, stall_seconds, horizon, film=None,
              race=False, follow=0, trace=None):
    """One start: the savestate, the countdown if there is one, the perturbation, then one lap or an end.

    With race, the episode goes on to the end of the race (three laps) instead of ending at one lap, and every
    kart's lap times are kept; with follow, the race is then run on for up to this many decisions without our input
    until every kart has finished, for the CPU karts' times. With trace, a list, the race state after every step."""
    state = dolphin.load(savestate)
    accelerate = True
    frames = deque(maxlen=history)
    state, frame = dolphin.step(0., accelerate=False)
    waited = 0
    while state['stage'] < RACING:
        state, frame = dolphin.step(0., accelerate=False)
        waited += 1
        if waited > 600:
            raise RuntimeError(f'the race did not start: {savestate}, {state}')
    begin = state['race_frame'] - FRAMES_PER_DECISION
    previous, times = list(state['karts']), [[None] * RACE_LAPS for _ in state['karts']]
    frames.append(shrink(frame, *size))
    action, steps = perturbation
    for _ in range(steps):
        state, frame = dolphin.step(steering[action], accelerate)
        note_laps(state, previous, times, begin)
        frames.append(shrink(frame, *size))
    while len(frames) < history:
        frames.appendleft(frames[0])
    start = previous_completion = state['race_completion']
    best, last_advance, decisions = start, 0, 0
    tail = deque(maxlen=TAIL_DECISIONS)
    rescues, last_rescue, backwards, position = [], -100, 0, np.array(state['position'])
    counts = [0] * len(steering)
    reason = 'horizon'
    while decisions < horizon:
        observation = np.concatenate(list(frames))
        choice = act(observation, state, frame)
        counts[choice] += 1
        state, frame = dolphin.step(steering[choice], accelerate)
        note_laps(state, previous, times, begin)
        if trace is not None:
            trace.append(state)
        decisions += 1
        # A fall: the game carries the kart back, its position jumps. Counted once per fall, with the progress there.
        moved, position = float(np.linalg.norm(np.array(state['position']) - position)), np.array(state['position'])
        if moved > RESCUE_JUMP and decisions - last_rescue > 30:
            rescues.append(round(float(best - start), 4))
        if moved > RESCUE_JUMP:
            last_rescue = decisions
        backwards += state['race_completion'] < previous_completion - 1e-5
        previous_completion = state['race_completion']
        tail.append((state['race_completion'], state['speed'], *state['position'], *state['rotation'], choice))
        frames.append(shrink(frame, *size))
        if film is not None:
            film.append(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA))
        # A new best counts as an advance only when it is a real one: race completion jitters by a little.
        if state['race_completion'] > best + 1e-3:
            best, last_advance = state['race_completion'], decisions
        if race and state['race_completion'] >= RACE_LAPS + 1:
            reason = 'finished'
            break
        if not race and state['race_completion'] - start >= 1.:
            reason = 'completed'
            break
        if state['stage'] >= FINISHED:
            reason = 'race_over'
            break
        if (decisions - last_advance) * 0.1 >= stall_seconds:
            reason = 'stalled'
            break
    place, seconds = state['place'], round((state['race_frame'] - begin) / 60., 2)
    for _ in range(follow):
        if all(t[-1] is not None for t in times):
            break
        state, frame = dolphin.step(0., accelerate=False)
        note_laps(state, previous, times, begin)
        if trace is not None:
            trace.append(state)
    episode = {'savestate': Path(savestate).name, 'perturb_action': action, 'perturb_steps': steps,
               'countdown_decisions': waited, 'start_completion': start, 'steps': decisions,
               'highest_progress': float(min(best - start, 1.)), 'completed': best - start >= 1.,
               'end_reason': reason, 'action_counts': counts, 'final_place': place, 'final_speed': state['speed'],
               'seconds': seconds,
               **({'controller_counts': dict(act.seen)} if hasattr(act, 'seen') else {}),
               # Falls the game rescued the kart from (the lap progress at each), and the seconds its race completion
               # went down (driving the wrong way, or being carried back).
               'rescues': rescues, 'backward_seconds': round(0.1 * backwards, 1),
               # The last decisions before the end, one row each: race completion, speed (units a frame), position
               # x y z, rotation x y z w, steering level. Privileged; only for telling how a start ended.
               'tail': [[round(float(value), 4) for value in row] for row in tail]}
    if race:
        episode.update({'race_progress': float(np.clip((best - start) / (RACE_LAPS + 1 - start), 0., 1.)),
                        'finished_race': reason == 'finished', 'lap_times': times[0], 'cpu_lap_times': times[1:]})
    return episode


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mkw-root', type=Path, required=True,
                        help="Folder with Wii-RL's dolphin0/, MarioKartSaveStates/ and game/mkw.iso (RMCP01)")
    parser.add_argument('--controller', choices=['pipeline', 'policy', 'minimap_graph', 'random', 'straight', 'oracle'],
                        required=True,
                        help='policy: a BTR policy that reads frames end to end (--checkpoint); minimap_graph: the '
                             'hand-written planner of tools/mkw/minimap.py, a baseline written for this game; oracle: '
                             "the teacher on the CPU karts' route (--routes), privileged, a diagnostic")
    parser.add_argument('--checkpoint', type=Path, help='The policy of --controller policy (kartbridge.rl.train)')
    parser.add_argument('--teacher', type=Path, default=Path('checkpoints/btr_geometry_teacher_seed831_600k.pt'))
    parser.add_argument('--road-model', type=Path, nargs='+')
    parser.add_argument('--mirror', action='store_true')
    parser.add_argument('--odometry', type=Path, help="Read the teacher's speed from the frames with this odometry")
    parser.add_argument('--speed', type=float, default=14., help='The constant speed given without --odometry')
    parser.add_argument('--states', default='MarioKartSaveStates',
                        help="The folder of savestates under --mkw-root: Wii-RL's RMCP01.s01 to s08, or the .sav files "
                             'of tools/mkw/states.py')
    parser.add_argument('--savestates', nargs='+', help='Savestate names to use; default: all of them')
    parser.add_argument('--perturbations', type=int, default=len(PERTURBATIONS),
                        help='Use the first this many perturbations of each savestate (a smoke test uses fewer)')
    parser.add_argument('--stall-seconds', type=float, default=5.)
    parser.add_argument('--horizon', type=int, default=3000, help='Decisions before an episode is cut')
    parser.add_argument('--film-dir', type=Path,
                        help='Write every episode as a 320x180 film at 10 decisions a second into this folder; put it '
                             'on a drive with room, about 1 MB an episode')
    parser.add_argument('--race', action='store_true',
                        help="Run each start to the end of the race (three laps), keeping every kart's lap times: "
                             'alone in a time trial, or among the CPU karts of a VS race')
    parser.add_argument('--follow', type=int, default=0,
                        help="With --race, on each savestate's first start, run the race on for up to this many "
                             'decisions after our episode, until every CPU kart has finished')
    parser.add_argument('--routes', type=Path, help='The oracle: the folder of routes of tools/mkw/route.py build')
    parser.add_argument('--scale', type=float, help='The oracle: metres per game unit (default: route.SCALE)')
    parser.add_argument('--sign', type=float, help="The oracle: +1 or -1, the side the kart's right is (route.SIGN)")
    parser.add_argument('--trace', type=Path, help="Write every start's race state, step by step, into this folder")
    parser.add_argument('--port', type=int, default=26400)
    parser.add_argument('--instance', type=int, default=0, help='Which copy of Dolphin, dolphin<instance>/')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.controller == 'pipeline':
        if args.road_model is None:
            parser.error('the pipeline needs --road-model')
        act, width, height, history, steering = pipeline(args)
    elif args.controller == 'oracle':
        if args.routes is None:
            parser.error('the oracle needs --routes')
        from tools.mkw.route import SCALE, SIGN
        args.scale = SCALE if args.scale is None else args.scale
        args.sign = SIGN if args.sign is None else args.sign
        current = {}
        act = oracle(args, lambda: current['track'])
        steering = configure(torch.load(args.teacher, map_location='cpu', weights_only=True)['config'])['source']['steering']
        width, height, history = 140, 75, 4
    elif args.controller == 'policy':
        if args.checkpoint is None:
            parser.error('--controller policy needs --checkpoint')
        act, width, height, history, steering = pixel_policy(args)
    else:
        steering = configure(torch.load(args.teacher, map_location='cpu', weights_only=True)['config'])['source']['steering']
        width, height, history = 140, 75, 4
        if args.controller == 'minimap_graph':
            from tools.mkw.minimap import MinimapPlanner
            act = MinimapPlanner(steering)
        elif args.controller == 'random':
            rng = np.random.default_rng(0)
            act = lambda observation, state, frame: int(rng.integers(len(steering)))
        else:
            act = lambda observation, state, frame: STRAIGHT
    states = sorted(path for path in (args.mkw_root / args.states).iterdir()
                    if path.name.startswith('RMCP01.s') or (path.suffix == '.sav' and path.stem != 'course_select'))
    if args.savestates:
        states = [path for path in states if path.name in args.savestates]
    # Each finished start is appended to <output>.partial.jsonl; started again after a crash, the driver keeps those
    # starts and runs only the rest.
    partial = args.output.with_name(args.output.stem + '.partial.jsonl')
    episodes, began = [], time.time()
    if partial.exists():
        episodes = [json.loads(line) for line in partial.read_text().splitlines() if line.strip()]
        print(f'resuming: {len(episodes)} starts from {partial}', flush=True)
    done = {(e['savestate'], e['perturb_action']) for e in episodes}
    dolphin = Dolphin(args.mkw_root, args.mkw_root / 'game' / 'mkw.iso', args.port, args.instance)
    try:
        for savestate in states:
            for perturbation in PERTURBATIONS[:args.perturbations]:
                if (savestate.name, perturbation[0]) in done:
                    continue
                film = [] if args.film_dir else None
                trace = [] if args.trace else None
                first = perturbation == PERTURBATIONS[0]
                if args.controller == 'oracle':
                    current['track'] = savestate.stem
                episode = run_start(dolphin, savestate, perturbation, act, (width, height), history, steering,
                                    args.stall_seconds, args.horizon, film, args.race, args.follow * first, trace)
                episodes.append({'control': args.controller, **episode})
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with partial.open('a') as stream:
                    stream.write(json.dumps(episodes[-1]) + '\n')
                label = savestate.stem if savestate.suffix == '.sav' else savestate.name[-3:]
                if film:
                    write_film(args.film_dir / f'{args.output.stem}_{label}_{perturbation[0]}.mp4', film)
                if trace:
                    write_trace(args.trace / f'{label}_{perturbation[0]}.npz', trace)
                print(json.dumps({key: episode[key] for key in ('savestate', 'perturb_action', 'start_completion',
                                                                'steps', 'highest_progress', 'end_reason',
                                                                'race_progress', 'lap_times') if key in episode}),
                      flush=True)
    finally:
        dolphin.close()
    report = {'game': f'Mario Kart Wii (RMCP01), savestates {args.states}', 'controller': args.controller,
              'kind_of_result': 'diagnostic' if args.controller == 'oracle' else 'zero-shot', 'checkpoint': args.checkpoint and args.checkpoint.name,
              'teacher': args.teacher.name, 'road_model': [p.name for p in args.road_model or []],
              'mirror': args.mirror, 'speed': f'odometry {args.odometry.name}' if args.odometry else args.speed,
              'stall_seconds': args.stall_seconds, 'race': args.race,
              'oracle': {'scale': args.scale, 'sign': args.sign} if args.controller == 'oracle' else None,
              'minutes': round((time.time() - began) / 60, 1),
              'summary': {args.controller: summarize(episodes, args.controller)}, 'episodes': episodes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    partial.unlink(missing_ok=True)
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
