"""Evaluate a trained BTR model on SuperTuxKart: greedy actions, noisy nets off (README eval protocol).

  python eval_stk.py --model runs/<run>/model_4M.model --episodes 20 [--video out.mp4]
  python eval_stk.py --ai --episodes 3            # built-in STK AI as a reference
Track/obs settings default to the run's args.json next to the model.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Wii-RL"))
sys.path.insert(0, str(HERE))

from stk_env import STKRaceEnv, N_ACTIONS, OBS_H, OBS_W  # noqa: E402


def load_policy(model_path, run_args, device):
    if run_args.get("algo") == "ppo":               # ppo_stk.py: continuous steering, deterministic (Gaussian mean)
        from ppo_stk import load_policy as load_ppo
        return load_ppo(model_path, device)
    from depth_da import frame_height
    from dino_net import patch_btr
    a = run_args
    patch_btr(a.get("obs", "gray"))
    from BTR import Agent
    FH = frame_height(a.get("obs", "gray"))
    agent = Agent(n_actions=N_ACTIONS, input_dims=[4, FH, OBS_W], device=device, num_envs=1, agent_name="eval",
                  total_frames=1, testing=True, batch_size=a.get("bs", 256), maxpool_size=a.get("maxpool_size", 6),
                  spectral=bool(a.get("spectral", 1)), taus=a.get("taus", 8), model_size=a.get("model_size", 2),
                  linear_size=a.get("linear_size", 512), ncos=a.get("ncos", 64), layer_norm=bool(a.get("layer_norm", 0)),
                  imagex=OBS_W, imagey=FH, max_mem_size=1024)
    agent.load_models(model_path)
    agent.disable_noise(agent.net)
    agent.eval_mode = True
    agent.min_sampling_size = 0

    @torch.no_grad()
    def policy(obs):
        q = agent.net.qvals(torch.tensor(obs[None], dtype=torch.float, device=device), advantages_only=True)
        return int(q.argmax(1).item())
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--ai", action="store_true", help="let STK's built-in AI drive (reference times)")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--track", default=None)
    ap.add_argument("--laps", type=int, default=None)
    ap.add_argument("--num_kart", type=int, default=None)
    ap.add_argument("--difficulty", type=int, default=None)
    ap.add_argument("--reverse", type=int, default=None)
    ap.add_argument("--obs", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--video", default=None, help="mp4 path; records the first episode")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--rescues", type=int, default=0, help="max game rescues per race when stuck (0 = race ends)")
    args = ap.parse_args()

    run_args = {}
    if args.model:
        p = Path(args.model).parent / "args.json"
        if p.exists():
            run_args = json.loads(p.read_text())
    get = lambda k, d: getattr(args, k) if getattr(args, k) is not None else run_args.get(k, d)
    if run_args.get("no_fire") and "KB_NO_FIRE" not in os.environ:     # item button off, as in training
        os.environ["KB_NO_FIRE"] = "1"
    if run_args.get("speed_cap") and "KB_SPEED_CAP" not in os.environ:   # drive at the speed cap it was trained with
        os.environ["KB_SPEED_CAP"] = str(run_args["speed_cap"])
    from depth_da import make_env
    env = make_env(track=get("track", "lighthouse"), laps=get("laps", 3), num_kart=get("num_kart", 1),
                     difficulty=get("difficulty", 2), reverse=bool(get("reverse", 0)), obs=get("obs", "gray"),
                     ai_driver=args.ai, seed=args.seed, max_rescues=args.rescues)
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    policy = (lambda obs: 0) if args.ai else load_policy(args.model, run_args, device)
    # repeat runs: KB_EVAL_EPS > 0 replaces that share of actions with random ones (seeded by --seed), so repeated
    # races of a deterministic greedy policy differ; 0 (default) = the usual greedy eval
    eps = float(os.environ.get("KB_EVAL_EPS", 0))
    if eps > 0 and not args.ai:
        rng_eps = np.random.default_rng(args.seed)
        greedy = policy
        policy = lambda obs: int(rng_eps.integers(N_ACTIONS)) if rng_eps.random() < eps else greedy(obs)

    writer = None
    results = []
    for ep in range(args.episodes):
        obs = env.reset()
        if args.video and ep == 0:
            writer = VideoPanel(args.video)
        ret = 0.0
        while True:
            a = policy(obs)
            obs, r, d, t, info = env.step(a)
            ret += r
            if writer is not None:
                writer.add(env, obs, a, ret)
            if d or t:
                break
        if writer is not None:
            writer.release()
            writer = None
        e = info["episode"]
        results.append(e)
        print(f"ep {ep:3d}: ret {e['ret']:6.1f}  laps {e['completion']:5.2f}  finished {int(e['finished'])}  "
              f"pos {e['position']}  race_time {e['race_time']:6.1f}s  stuck {int(e['stuck'])}  "
              f"rescues {e.get('rescues', 0)} at {e.get('rescue_at', [])}", flush=True)

    comp = np.array([e["completion"] for e in results])
    fin = np.array([e["finished"] for e in results])
    times = [e["race_time"] for e in results if e["finished"]]
    print(f"\n{len(results)} episodes | finish rate {fin.mean():.2f} | mean laps {comp.mean():.2f} "
          f"(IQM {iqm(comp):.2f}) | mean race time (finished) {np.mean(times) if times else float('nan'):.1f}s | "
          f"mean position {np.mean([e['position'] for e in results]):.2f}")
    os._exit(0)  # pystk2.clean() segfaults at exit


class VideoPanel:
    """Game view (RGB) | what the network sees (last input frame) + action and progress overlay."""

    def __init__(self, path, scale=2):
        import cv2
        self.cv2, self.s = cv2, scale
        self.w = None
        self.path = path

    def add(self, env, obs, action, ret):
        cv2 = self.cv2
        from stk_env import decode_action
        rgb = np.asarray(env.race.render_data[0].image)
        h, w = rgb.shape[:2]
        left = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (w * self.s, h * self.s))
        right = cv2.cvtColor(cv2.resize(obs[-1][:OBS_H], (w * self.s, h * self.s), interpolation=cv2.INTER_NEAREST),
                             cv2.COLOR_GRAY2BGR)
        frame = np.concatenate([left, np.full((h * self.s, 8, 3), 30, np.uint8), right], axis=1)
        bar = np.full((70, frame.shape[1], 3), 24, np.uint8)
        steer, drift, fire = decode_action(action)
        k = env._kart()
        txt1 = f"steer {steer:+.1f}   drift {'ON ' if drift else 'off'}   item {'FIRE' if fire else '-'}"
        txt2 = (f"laps {env._completion():4.2f}/{env.laps}   return {ret:5.1f}   speed {k.speed:4.1f}   "
                f"time {env.state.time:5.1f}s")
        cv2.putText(bar, txt1, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
        cv2.putText(bar, txt2, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        # steering gauge
        cx, cy, half = frame.shape[1] - 160, 35, 120
        cv2.line(bar, (cx - half, cy), (cx + half, cy), (90, 90, 90), 2)
        cv2.circle(bar, (int(cx + steer * half), cy), 10, (214, 120, 42), -1)
        cv2.putText(frame, "game view", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "network input (140x75)", (w * self.s + 18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)
        frame = np.concatenate([frame, bar], axis=0)
        if self.w is None:
            self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (frame.shape[1], frame.shape[0]))
        self.w.write(frame)

    def release(self):
        if self.w is not None:
            self.w.release()


def iqm(x):
    x = np.sort(np.asarray(x))
    n = len(x)
    return x[n // 4: n - n // 4].mean() if n >= 4 else x.mean()


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
