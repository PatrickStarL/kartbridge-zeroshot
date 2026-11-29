"""Record greedy rollouts of a checkpoint for the web viewer: one H.264 mp4 + per-frame telemetry JSON.

Video frame layout (side by side, one decode keeps both views in sync):
  [ game view, RGB 560x300 ] [ network input, last gray frame 140x75 upscaled to 560x300 ]

  python record_rollout.py --model ../runs/<run>/model_1M.model --episodes 3 --out viewer/
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Wii-RL"))
sys.path.insert(0, str(HERE))

from stk_env import STKRaceEnv, STEER_VALUES, decode_action, OBS_H, OBS_W  # noqa: E402

VW, VH = int(os.environ.get("REC_W", 560)), int(os.environ.get("REC_H", 300))


def main():
    import torch
    import imageio_ffmpeg
    from BTR import Agent

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--track", default=None, help="drive a different track than the policy was trained on")
    ap.add_argument("--label", default=None, help="checkpoint label shown in the viewer, e.g. '250k steps'")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    run_args = json.loads((Path(args.model).parent / "args.json").read_text())
    train_track = run_args["track"]
    if args.track:
        run_args["track"] = args.track
    device = torch.device("cpu")
    from depth_da import frame_height
    from dino_net import patch_btr
    patch_btr(run_args["obs"])
    FH = frame_height(run_args["obs"])
    agent = Agent(n_actions=20, input_dims=[4, FH, OBS_W], device=device, num_envs=1, agent_name="rec",
                  total_frames=1, testing=True, model_size=run_args["model_size"], linear_size=run_args["linear_size"],
                  ncos=run_args["ncos"], taus=run_args["taus"], spectral=bool(run_args["spectral"]),
                  maxpool_size=run_args["maxpool_size"], layer_norm=bool(run_args["layer_norm"]),
                  imagex=OBS_W, imagey=FH, max_mem_size=1024)
    agent.load_models(args.model)
    agent.disable_noise(agent.net)

    from depth_da import make_env
    env = make_env(track=run_args["track"], laps=run_args["laps"], num_kart=run_args["num_kart"],
                     obs=run_args["obs"], seed=args.seed)

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    video_path = out / "rollout.mp4"
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{2 * VW}x{VH}", "-r", "15", "-i", "-", "-c:v", "libx264", "-preset", "slow",
                             "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_path)],
                            stdin=subprocess.PIPE)

    frames, episodes = [], []
    for ep in range(args.episodes):
        obs = env.reset()
        ret, start = 0.0, len(frames)
        while True:
            with torch.no_grad():
                q = agent.net.qvals(torch.tensor(obs[None], dtype=torch.float), advantages_only=True)[0].numpy()
            a = int(q.argmax())
            obs, r, d, t, info = env.step(a)
            ret += r
            rgb = np.asarray(env.race.render_data[0].image)
            left = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (VW, VH), interpolation=cv2.INTER_AREA)
            right = cv2.cvtColor(cv2.resize(obs[-1][:OBS_H], (VW, VH), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            proc.stdin.write(np.ascontiguousarray(np.concatenate([left, right], axis=1)).tobytes())
            steer, drift, fire = decode_action(a)
            k = env._kart()
            frames.append(dict(ep=ep, a=a, steer=steer, drift=int(drift), fire=int(fire), r=round(float(r), 2),
                               ret=round(ret, 2), laps=round(env._completion(), 4), speed=round(float(k.speed), 2),
                               t=round(float(env.state.time), 2), q=[round(float(v), 3) for v in q],
                               xz=[round(float(k.location[0]), 2), round(float(k.location[2]), 2)]))
            if d or t:
                break
        e = info["episode"]
        episodes.append(dict(ep=ep, start=start, end=len(frames), ret=e["ret"], laps=round(e["completion"], 3),
                             finished=e["finished"], stuck=e["stuck"], race_time=round(e["race_time"], 1)))
        print(f"ep {ep}: {episodes[-1]}", flush=True)

    proc.stdin.close()
    proc.wait()

    # training curve summary for the viewer (from the run's episodes.csv)
    import csv
    rows = list(csv.DictReader(open(Path(args.model).parent / "episodes.csv")))
    steps = np.array([int(r["step"]) for r in rows])
    comp = np.array([float(r["completion"]) for r in rows])
    order = np.argsort(steps, kind="stable")
    steps, comp = steps[order], comp[order]
    nb = 60
    edges = np.linspace(0, steps.max(), nb + 1)
    curve = []
    for i in range(nb):
        m = (steps > edges[i]) & (steps <= edges[i + 1])
        if m.any():
            curve.append([int(edges[i + 1]), round(float(comp[m].mean()), 4), round(float(comp[m].max()), 4)])

    # track outline for the mini map (x, z of each path segment start), and checkpoint step count:
    # Wii-RL names checkpoints model_<env_steps // 250k>M, so model_4M = 1M steps
    pn = np.array(env.track_info.path_nodes)
    track_path = [[round(float(a[0][0]), 2), round(float(a[0][2]), 2)] for a in pn]
    import re
    mnum = re.search(r"_(\d+)M\.model$", Path(args.model).name)
    ckpt_steps = int(mnum.group(1)) * 250_000 if mnum else None

    # greedy checkpoint evaluations written by auto_eval.sh: "model_NM (Xk steps) | 10 episodes | finish rate F | mean laps L ... | mean race time (finished) T s"
    evals = []
    ev_path = Path(args.model).parent / "evals.log"
    if ev_path.exists():
        for line in ev_path.read_text().splitlines():
            mm = re.match(r"model_(\d+)M .*?finish rate ([\d.]+) \| mean laps ([\d.]+)", line)
            if not mm:
                continue
            tt = re.search(r"race time \(finished\) ([\d.]+)s", line)
            evals.append([int(mm.group(1)) * 250_000, float(mm.group(2)), float(mm.group(3)),
                          float(tt.group(1)) if tt else None])

    meta = dict(model=Path(args.model).name, evals=evals, label=args.label, ckpt_steps=ckpt_steps, track_path=track_path,
                track_length=round(float(env.track_info.length), 1), run=Path(args.model).parent.name,
                track=run_args["track"], train_track=train_track, laps=run_args["laps"], obs=run_args["obs"], fps=15,
                steer_values=STEER_VALUES, view_w=VW, view_h=VH, episodes=episodes, frames=frames,
                train_curve=curve, train_steps=int(steps.max()), train_episodes=len(rows), ai_race_time=json.loads((HERE / "ai_reference.json").read_text())[run_args["track"]]["ai_time"])
    (out / "telemetry.json").write_text(json.dumps(meta, separators=(",", ":")))
    print(f"wrote {video_path} ({video_path.stat().st_size / 1e6:.1f} MB) and telemetry.json ({len(frames)} frames)")
    os._exit(0)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
