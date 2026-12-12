"""Train BTR (Wii-RL's Agent, unmodified) on SuperTuxKart.

The loop is Wii-RL's BTR.py main() with DolphinEnv swapped for STKVecEnv, plus:
  - per-episode CSV log (completion, finished, position, race time)
  - --max_mem_size (Wii-RL's 2^20 replay needs 12.8 GB; we have 12 GB total)
  - --min_sampling_size override and --dump_batch for checking replay states before a real run

Usage (GPU):  GALLIUM_DRIVER=d3d12 python train_stk.py --track lighthouse --envs 8
Resume:       python train_stk.py --resume runs/<run> [--steps N]   (same run dir, settings from its args.json)
Clean stop:   kill -TERM <pid>  (or -USR1): finishes the current step, saves resume_latest.model + resume_latest.json, exits.

What a resume keeps: network weights (online + target from the same file) and the step count, so checkpoint names,
logs and the eval loop carry on in the same run dir. What it cannot keep: the replay buffer and Adam's moments (never
saved; ~4 GB of RAM). So learning pauses until --refill transitions from the current policy (1% epsilon + noisy nets,
no random warm-up) are back in the buffer, and the curve may show a short dip. Each resume is logged in resumes.json.

Smoke (CPU):  LIBGL_ALWAYS_SOFTWARE=1 python train_stk.py --device cpu --steps 3000 --min_sampling_size 1000 \
                  --max_mem_size 8192 --bs 32 --envs 4 --dump_batch
"""
import argparse
import csv
import threading
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Wii-RL"))
sys.path.insert(0, str(HERE))

from stk_env import STKVecEnv, N_ACTIONS, OBS_H, OBS_W  # noqa: E402


def main():
    # torch / BTR are imported here, not at module level: spawn re-imports this module in every STK worker,
    # and a top-level torch import cost ~500 MB of RAM per worker.
    import torch
    from BTR import Agent

    ap = argparse.ArgumentParser()
    # environment
    ap.add_argument("--track", default="lighthouse",
                    help="one track, a comma list (env i drives tracks[i %% n]) or @file (random track per episode)")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--num_kart", type=int, default=1)
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--reverse", type=int, default=0)
    ap.add_argument("--obs", default="gray", choices=["gray", "depth_gt", "depth_da", "depth_da_dino", "road_mask"])
    ap.add_argument("--offroad_penalty", type=float, default=0.0, help="reward per step off the road (game flag)")
    ap.add_argument("--offroad_max_s", type=float, default=None, help="end with -1 after this long off the road")
    ap.add_argument("--augment", type=int, default=1, help="road_mask: noisy-mask augmentation during training")
    ap.add_argument("--speed_cap", type=float, default=0.0,
                    help="m/s; gas released at or above it (0 = off). Saved in args.json: eval_stk / run_mkw drive with it")
    ap.add_argument("--speed_cap_range", default="", help="'lo,hi': training draws the cap per episode in [lo, hi]")
    ap.add_argument("--no_fire", type=int, default=0, help="1: the item button is never pressed (saved in args.json)")
    ap.add_argument("--overlap_learn", type=int, default=0,
                    help="run agent.learn() in a thread while the env step + observation processing run (joined "
                         "before the transition is stored and the next action is chosen)")
    ap.add_argument("--envs", type=int, default=8, help="must divide 64 (Wii-RL replay_period = 64 / envs)")
    ap.add_argument("--steps", type=int, default=None, help="decision steps (1/15 s each); default 30M, or the run's own on --resume")
    ap.add_argument("--seed", type=int, default=0)
    # agent (Wii-RL defaults)
    ap.add_argument("--device", default=None)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--nstep", type=int, default=3)
    ap.add_argument("--maxpool_size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--munch_alpha", type=float, default=0.9)
    ap.add_argument("--grad_clip", type=int, default=10)
    ap.add_argument("--spectral", type=int, default=1)
    ap.add_argument("--discount", type=float, default=0.997)
    ap.add_argument("--taus", type=int, default=8)
    ap.add_argument("--c", type=int, default=500)
    ap.add_argument("--linear_size", type=int, default=512)
    ap.add_argument("--model_size", type=float, default=2)
    ap.add_argument("--ncos", type=int, default=64)
    ap.add_argument("--per_alpha", type=float, default=0.2)
    ap.add_argument("--layer_norm", type=int, default=0)
    ap.add_argument("--eps_steps", type=int, default=2_000_000)
    ap.add_argument("--eps_disable", type=int, default=1)
    # memory / run control
    ap.add_argument("--max_mem_size", type=int, default=2 ** 18, help="transitions; must be a power of 2")
    ap.add_argument("--min_sampling_size", type=int, default=200_000)
    ap.add_argument("--save_every", type=int, default=250_000)
    ap.add_argument("--run_dir", default=str(HERE.parent / "runs"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", default=None, help="run dir to continue (latest checkpoint or resume_latest.model)")
    ap.add_argument("--refill", type=int, default=200_000, help="on --resume: transitions to collect before learning restarts")
    ap.add_argument("--dump_batch", action="store_true", help="save a sampled replay batch as PNG and exit")
    args = ap.parse_args()
    resume = None
    if args.resume:
        rd = Path(args.resume)
        saved = json.loads((rd / "args.json").read_text())
        keep = {"steps": args.steps, "resume": args.resume, "refill": args.refill, "device": args.device}
        for k, v in saved.items():
            setattr(args, k, v)
        for k, v in keep.items():
            if v is not None or k in ("resume", "refill"):
                setattr(args, k, v)
        resume = find_resume_point(rd, args.save_every)
    if args.steps is None:
        args.steps = 30_000_000
    # speed cap and mask go to the STK workers through the environment (spawned workers inherit it)
    if getattr(args, "speed_cap", 0):
        os.environ["KB_SPEED_CAP"] = str(args.speed_cap)
    if getattr(args, "speed_cap_range", ""):
        os.environ["KB_SPEED_CAP_RANGE"] = args.speed_cap_range
    if getattr(args, "no_fire", 0):
        os.environ["KB_NO_FIRE"] = "1"
    if getattr(args, "mask", None):
        os.environ["KB_MASK"] = args.mask
    else:
        args.mask = os.environ.get("KB_MASK", "v9")

    assert 64 % args.envs == 0, "--envs must divide 64"
    assert args.max_mem_size & (args.max_mem_size - 1) == 0, "--max_mem_size must be a power of 2"

    if resume:
        out = Path(args.resume)
    else:
        name = args.name or f"BTR_STK_{args.track}_{args.obs}_k{args.num_kart}_s{args.seed}"
        out = Path(args.run_dir) / name
        i = 1
        while out.exists():
            out = Path(args.run_dir) / f"{name}_{i}"
            i += 1
        out.mkdir(parents=True)
        (out / "args.json").write_text(json.dumps({k: v for k, v in vars(args).items() if k not in ("resume", "refill")}, indent=2))
    print(f"run dir: {out}", flush=True)

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}", flush=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from depth_da import make_vec_env
    env = make_vec_env(args.envs, seed=args.seed, device=device, track=args.track, laps=args.laps, num_kart=args.num_kart,
                    difficulty=args.difficulty, reverse=bool(args.reverse), obs=args.obs,
                    offroad_penalty=getattr(args, "offroad_penalty", 0.0), offroad_max_s=getattr(args, "offroad_max_s", None),
                    augment_masks=bool(getattr(args, "augment", 1)))

    from depth_da import frame_height
    from dino_net import patch_btr
    patch_btr(args.obs)
    FH = frame_height(args.obs)
    agent = Agent(n_actions=N_ACTIONS, input_dims=[4, FH, OBS_W], device=device, num_envs=args.envs,
                  agent_name=str(out / "model"), total_frames=args.steps, testing=False, batch_size=args.bs,
                  lr=args.lr, maxpool_size=args.maxpool_size, target_replace=args.c, spectral=bool(args.spectral),
                  discount=args.discount, taus=args.taus, model_size=args.model_size, linear_size=args.linear_size,
                  ncos=args.ncos, replay_period=64 // args.envs, framestack=4, per_alpha=args.per_alpha,
                  layer_norm=bool(args.layer_norm), eps_steps=args.eps_steps, eps_disable=bool(args.eps_disable),
                  n=args.nstep, munch_alpha=args.munch_alpha, grad_clip=args.grad_clip, imagex=OBS_W, imagey=FH,
                  max_mem_size=args.max_mem_size, spi=1)
    agent.min_sampling_size = args.min_sampling_size
    assert args.min_sampling_size <= args.max_mem_size

    start = 0
    if resume:
        start, ckpt = resume
        agent.load_models(str(ckpt))                       # online and target net
        agent.env_steps = start                            # checkpoint names / eps schedule continue from here
        e = agent.epsilon                                  # BTR decays eps geometrically, once per stored transition
        e.eps = max(e.eps_final + (e.eps - e.eps_final) * (1 - 1 / e.steps) ** start, e.eps_final)
        agent.min_sampling_size = start + min(args.refill, args.max_mem_size)   # learning waits for the refill
        print(f"resumed from {ckpt.name} at step {start}: eps {agent.epsilon.eps:.3f}, "
              f"learning restarts at step {agent.min_sampling_size}", flush=True)
        rj = out / "resumes.json"
        hist = json.loads(rj.read_text()) if rj.exists() else []
        hist.append(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), checkpoint=ckpt.name, step=start,
                         learning_restarts_at=agent.min_sampling_size, steps_target=args.steps))
        rj.write_text(json.dumps(hist, indent=1))

    # clean stop: SIGTERM / SIGUSR1 -> leave the loop after the current step, save resume_latest, exit
    import signal
    stop = {"sig": None}
    def _on_signal(signum, frame):
        stop["sig"] = signum
        print(f"signal {signum}: stopping after this step", flush=True)
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGUSR1, _on_signal)

    new_log = not (resume and (out / "episodes.csv").exists())
    log_f = open(out / "episodes.csv", "w" if new_log else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["step", "wall_s", "env", "ret", "ep_steps", "completion", "ckpts", "finished", "position",
                      "race_time", "stuck", "track", "offroad_frac", "offroad_end"])
    env_tracks = args.track.split(",")

    observation, _ = env.reset()
    steps, t_start = start, time.time()
    next_save = (start // args.save_every + 1) * args.save_every
    last_steps, last_time = start, time.time()
    finished_ok = False
    recent = []

    try:
        while steps < args.steps and stop["sig"] is None:
            steps += args.envs
            action = agent.choose_action(observation)
            env.step_async(action)
            if getattr(args, "overlap_learn", 0):
                lt = threading.Thread(target=agent.learn)
                lt.start()
                observation_, reward, done_, trun_, info = env.step_wait()
                lt.join()
            else:
                agent.learn()
                observation_, reward, done_, trun_, info = env.step_wait()

            for stream in range(args.envs):
                ep = info["episode"][stream]
                if ep is not None:
                    recent.append(ep)
                    log.writerow([steps, round(time.time() - t_start, 1), stream, ep["ret"], ep["steps"],
                                  round(ep["completion"], 4), ep["ckpts"], int(ep["finished"]), ep["position"],
                                  round(ep["race_time"], 2), int(ep["stuck"]),
                                  ep.get("track", env_tracks[stream % len(env_tracks)]),
                                  round(ep.get("offroad_frac", 0.0), 3), int(ep.get("offroad_end", False))])
                next_obs = observation_[stream] if not trun_[stream] else info["final_observation"][stream]
                agent.store_transition(observation[stream], action[stream], reward[stream], next_obs,
                                       done_[stream], trun_[stream], stream=stream)
            observation = observation_

            if args.dump_batch and agent.env_steps >= args.min_sampling_size + 64:
                dump_batch(agent, out)
                break

            if steps % (args.envs * 150) == 0 and recent:
                r = recent[-50:]
                fps = (steps - last_steps) / (time.time() - last_time)
                print(f"step {steps:>9d} | ret {np.mean([e['ret'] for e in r]):6.2f} | "
                      f"laps {np.mean([e['completion'] for e in r]):5.2f} | "
                      f"finish {np.mean([e['finished'] for e in r]):4.2f} | eps {len(recent)} | "
                      f"grad {agent.grad_steps} | {fps:5.0f} steps/s"
                      + (f" | offroad {np.mean([e.get('offroad_frac', 0) for e in r]):4.2f}" if "offroad_frac" in r[-1] else "")
                      + (f" | mask/game on-road agree {env.onroad_agreement():.3f}" if hasattr(env, "onroad_agreement") else ""),
                      flush=True)
                log_f.flush()
                last_steps, last_time = steps, time.time()

            if steps >= next_save:
                agent.save_model()
                next_save += args.save_every
        finished_ok = steps >= args.steps
    finally:
        log_f.close()
        if not args.dump_batch:
            if finished_ok:
                agent.save_model()
            else:
                # stopped early (signal or crash): weights at the exact step, never overwriting a model_<N>M checkpoint
                agent.net.save_checkpoint(str(out / "resume_latest"))
                (out / "resume_latest.json").write_text(json.dumps(dict(step=int(agent.env_steps),
                                                                        time=time.strftime("%Y-%m-%d %H:%M:%S"))))
                print(f"saved resume_latest.model at step {agent.env_steps}", flush=True)
        env.close()
    print("done" if finished_ok else "stopped", flush=True)


def find_resume_point(run_dir, save_every):
    """(step, path) of the newest weights in a run: resume_latest.model if newer than the last model_<N>M."""
    import re
    best = (0, None)
    for m in run_dir.glob("model_*M.model"):
        mm = re.match(r"model_(\d+)M\.model$", m.name)
        if mm and int(mm.group(1)) * save_every >= best[0]:
            best = (int(mm.group(1)) * save_every, m)
    rl = run_dir / "resume_latest.json"
    if rl.exists() and (run_dir / "resume_latest.model").exists():
        st = json.loads(rl.read_text())["step"]
        if st > best[0]:
            best = (st, run_dir / "resume_latest.model")
    assert best[1] is not None, f"no checkpoint in {run_dir}"
    return best


def dump_batch(agent, out):
    """Save sampled (state, n_state) stacks from the PER buffer. BTR authors: check your states before training."""
    import cv2
    _, states, actions, rewards, n_states, dones, _ = agent.memory.sample(64)
    s = states.cpu().numpy().astype(np.uint8)[:, :, :OBS_H]   # depth part only (dino rows are packed features)
    ns = n_states.cpu().numpy().astype(np.uint8)[:, :, :OBS_H]
    rows = []
    for i in range(8):
        rows.append(np.concatenate(list(s[i]) + [np.full((OBS_H, 6), 255, np.uint8)] + list(ns[i]), axis=1))
    cv2.imwrite(str(out / "replay_batch.png"), np.concatenate(rows, axis=0))
    # n_state = frames [n, n+4) of the same window, so n_state[0] must equal state[n] (unless the episode ended)
    nd = ~dones.cpu().numpy()
    n = agent.n
    shift_ok = [np.array_equal(ns[i, 0], s[i, n]) for i in range(len(s))]
    print(f"stack shift check (non-terminal): {sum(o for o, d in zip(shift_ok, nd) if d)}/{nd.sum()} ok", flush=True)
    print("batch rewards (first 8)", rewards.cpu().numpy()[:8].round(3).tolist(),
          "actions", actions.cpu().numpy()[:8].tolist(), flush=True)
    print(f"saved {out / 'replay_batch.png'}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
    os._exit(0)
