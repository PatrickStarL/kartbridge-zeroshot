"""Zero-shot test of the STK road-mask policy on Mario Kart Wii (Dolphin), Time Trial = one racer, no CPUs.

  python run_mkw.py --tracks luigi_circuit,moo_moo_meadows --mask v9 --hud 1 --out /.../runs/mkw/v9_hud

Per track: load the Time Trial savestate (countdown), wait for GO, then the policy drives with A held.
  action (STK's 20): steer -> stick X, drift -> R (manual drift), fire -> L (use item = mushroom in Time Trial)
  progress: the game's race completion (1.0 at the line, 4.0 = 3 laps done); laps = clip(completion - 1, 0, 3)
  end: 3 laps done, or no new checkpoint (10 per lap) for 700 frames (11.7 s) = the STK one-try rule, or 10 min
HUD (--hud 1): the HUD layer is found per race as the pixels that change between the first countdown frame (no HUD yet) and a frame
  after GO with the kart still standing (only inside the item / time / lap / minimap corners), dilated, and inpainted
  out of the frame before the road mask is made, so the minimap / counters never become road or edges.
Writes <out>/<track>.json (result), <track>.mp4 (game | network input), hud_<track>.png.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing.connection import Listener
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
KB = HERE.parent
sys.path.insert(0, str(KB))
sys.path.insert(0, str(KB.parent / "Wii-RL"))

PROJ = KB.parent
MKW_TOP = 80.0    # Mario Kart normal top speed in its own units (cruising 70-80; 115 only while boosting)
STATES = PROJ / "runs/mkw/states"
LAUNCH = HERE / "launch_ctl.sh"
SW, SH = 417, 228                           # frame size sent by race_script.py
KART_MKW = (0.53, 0.86, 0.42, 0.58)          # Mario + Standard Kart M on screen (y0, y1, x0, x1), measured
UNDER_MKW = [(0.86, 0.97, 0.40, 0.60)]       # road right below the kart (mask on-road test)
HUD_BOXES = [(0.00, 0.30, 0.00, 0.22),       # item box (top left)
             (0.00, 0.30, 0.55, 1.00),       # time + lap (top right)
             (0.30, 0.95, 0.68, 0.97)]       # minimap (right)
STEER = [-1.0, -0.4, 0.0, 0.4, 1.0]
CKPT_PER_LAP, NO_PROGRESS_STEPS, MAX_STEPS = 10, 175, 9000


def box_px(H, W, b):
    y0, y1, x0, x1 = b
    return slice(int(y0 * H), int(np.ceil(y1 * H))), slice(int(x0 * W), int(np.ceil(x1 * W)))


def hud_mask(before, after):
    """pixels that appear when the race starts (HUD), inside the HUD corners only"""
    d = np.abs(before.astype(np.int16) - after.astype(np.int16)).max(-1) > 30
    H, W = d.shape
    allow = np.zeros((H, W), bool)
    for b in HUD_BOXES:
        allow[box_px(H, W, b)] = True
    m = (d & allow).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(bool)


class Masker:
    def __init__(self, device, hud):
        import road_mask_v6 as v6
        import road_probe as rp
        v6.GAMES["mkwk"] = dict(kart=KART_MKW, seeds=v6.GAMES["mkw"]["seeds"])
        rp.UNDER["mkwk"] = UNDER_MKW
        cv2.setNumThreads(2)
        self.pm = rp.ProbeMasker(device, threads=1, game="mkwk", post_size=(140, 75))
        self.hud_on = hud
        self.hud = None
        allow = np.zeros((SH, SW), bool)
        for b in HUD_BOXES:
            allow[box_px(SH, SW, b)] = True
        self.allow = allow

    def reset(self, before, after):
        self.pm.mem.pop(0, None)
        self.hud0 = hud_mask(before, after) if self.hud_on else None
        self.hud = self.hud0
        self.n, self.s1, self.s2 = 0, np.zeros((SH, SW, 3), np.float64), np.zeros((SH, SW, 3), np.float64)

    def observe(self, rgb, moving):
        """HUD = also every pixel in the HUD corners that stays the same while the kart drives (the minimap is
        half transparent, so the start/GO difference alone misses parts of it). Refreshed every 15 moving steps."""
        if not self.hud_on or not moving:
            return
        x = rgb.astype(np.float64)
        self.n += 1; self.s1 += x; self.s2 += x * x
        if self.n >= 30 and self.n % 15 == 0:
            sd = np.sqrt(np.maximum(self.s2 / self.n - (self.s1 / self.n) ** 2, 0)).max(-1)
            static = ((sd < 8) & self.allow).astype(np.uint8)
            static = cv2.morphologyEx(static, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            self.hud = self.hud0 | cv2.dilate(static, np.ones((5, 5), np.uint8)).astype(bool)

    def clean(self, rgb):
        if self.hud is None:
            return rgb
        return cv2.inpaint(rgb, self.hud.astype(np.uint8), 3, cv2.INPAINT_TELEA)

    def __call__(self, rgb):
        x = cv2.resize(self.clean(rgb), (266, 140), interpolation=cv2.INTER_AREA)
        road, on = self.pm(x[None])
        out = np.where(road[0], 255, 0).astype(np.uint8)
        out[box_px(75, 140, KART_MKW)] = 128
        return out, bool(on[0])


def recv(conn, s=300):
    if not conn.poll(s):
        raise TimeoutError("Dolphin did not answer")
    return conn.recv()


def frame(b):
    return np.frombuffer(b, np.uint8).reshape(SH, SW, 3)


class Video:
    def __init__(self, path):
        self.path, self.w = path, None

    def add(self, rgb, obs, steer, drift, fire, laps, t):
        left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        right = cv2.cvtColor(cv2.resize(obs, (SW, SH), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        f = np.concatenate([left, np.full((SH, 6, 3), 30, np.uint8), right], 1)
        bar = np.full((40, f.shape[1], 3), 24, np.uint8)
        cv2.putText(bar, f"steer {steer:+.1f}  drift {'ON ' if drift else 'off'}  item {'FIRE' if fire else '-'}   "
                    f"laps {laps:4.2f}/3   time {t:5.1f}s", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
        f = np.concatenate([f, bar], 0)
        if self.w is None:
            self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 15, (f.shape[1], f.shape[0]))
        self.w.write(f)

    def close(self):
        if self.w is not None:
            self.w.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--resets", type=int, default=0, help="when stuck: back up for 1.5 s and go on, up to this many times")
    ap.add_argument("--laps_target", type=float, default=3, help="the race counts as finished at this many laps")
    ap.add_argument("--model", default=str(PROJ / "runs/BTR_STK_proc272_road_mask_s0/model_37M.model"))
    ap.add_argument("--mask", default="v9", choices=["v9", "v95", "v10", "v11"])
    ap.add_argument("--hud", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", type=int, default=26400)
    ap.add_argument("--max_steps", type=int, default=MAX_STEPS)
    ap.add_argument("--gpu_render", type=int, default=0, help="1 = Dolphin renders on the GPU (default llvmpipe)")
    ap.add_argument("--swerve", type=int, default=0, help="1: every 8 s steer hard to one side for 1.2 s (off-road "
                    "frames for the road probe, like collect_road_probe.py --mode swerve on SuperTuxKart)")
    ap.add_argument("--bank", default="", help="dir: also save every frame (266x140, HUD in) + the game's off-road flag")
    a = ap.parse_args()
    if a.mask in ("v10", "v11"):
        a.hud = 0          # v10 finds and removes overlays itself, game-independent
    os.environ["KB_MASK"] = a.mask
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(4)

    from eval_stk import load_policy
    run_args = json.loads((Path(a.model).parent / "args.json").read_text())
    policy = load_policy(a.model, run_args, device)
    eps = float(os.environ.get("KB_EVAL_EPS", 0))   # repeat runs: share of random actions (seed KB_EVAL_SEED); 0 = greedy
    if eps > 0:
        rng_eps = np.random.default_rng(int(os.environ.get("KB_EVAL_SEED", 0)))
        greedy = policy
        policy = lambda obs: int(rng_eps.integers(20)) if rng_eps.random() < eps else greedy(obs)
    # speed cap the policy was trained with (STK m/s, top ~23) -> the same share of Mario Kart's top speed (~115)
    cap = float(run_args.get("speed_cap", 0)) / 23.0 * MKW_TOP if run_args.get("speed_cap") else 0.0
    nofire = bool(run_args.get("no_fire")) or os.environ.get("KB_NO_FIRE", "0") == "1"
    masker = Masker(device, bool(a.hud))

    lis = Listener(("localhost", a.port), authkey=b"kartbridge")
    env = dict(os.environ, KB_MKW_PORT=str(a.port), DUSER=str(PROJ / f"runs/mkw/duser_{a.port}"))
    if not a.gpu_render:
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    if not Path(env["DUSER"]).exists():
        subprocess.run(["cp", "-r", str(PROJ / "runs/mkw/duser"), env["DUSER"]], check=True)
    log = open(out / f"dolphin_{a.port}.log", "w")
    proc = subprocess.Popen([str(LAUNCH), str(HERE / "race_script.py"), "-C", "Dolphin.Core.CPUThread=False"],
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    lis._listener._socket.settimeout(300)
    conn = lis.accept()
    print("dolphin connected", flush=True)
    try:
        for track in a.tracks.split(","):
            if (out / f"{track}.json").exists():
                continue
            t0 = time.time()
            conn.send(("reset", str(STATES / f"{track}.sav")))
            _, before, after, m = recv(conn)
            before, after = frame(before), frame(after)
            masker.reset(before, after)
            if masker.hud is not None:
                vis = np.concatenate([after, np.where(masker.hud[..., None], np.array([255, 0, 255], np.uint8), after),
                                      masker.clean(after)], 1)
                cv2.imwrite(str(out / f"hud_{track}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            obs1, _ = masker(after)
            stack = np.repeat(obs1[None], 4, 0)
            rgb = after
            ckpts = [1.0 + (i + 1) / CKPT_PER_LAP for i in range(3 * CKPT_PER_LAP)] + [1e9]
            ci = 0
            while m["race_com"] > ckpts[ci]:
                ci += 1
            since, steps, onroad, end = 0, 0, 0, "max_steps"
            resets, reset_at = 0, []
            offs, ons, bank, speeds = [], [], [], []
            vid = Video(str(out / f"raw_{track}.mp4"))
            best = m["race_com"]
            while steps < a.max_steps:
                act = policy(stack)
                if np.ndim(act) == 1:          # PPO: continuous steer, drift, fire
                    steer, drift, fire = float(np.clip(act[0], -1, 1)), bool(act[1] > 0.5), bool(act[2] > 0.5)
                else:
                    steer, drift, fire = STEER[act // 4], bool((act // 2) % 2), bool(act % 2)
                fire = fire and not nofire
                if a.swerve and 60 <= steps % 120 < 78:
                    steer, drift, fire = (1.0 if (steps // 120) % 2 else -1.0), False, False
                conn.send(("step", steer, drift, fire, not (cap > 0 and m["speed"] >= cap)))
                _, fb, m = recv(conn)
                rgb = frame(fb)
                masker.observe(rgb, m["speed"] > 30)
                obs, on = masker(rgb)
                offs.append(bool(m.get("surf", 0) & (1 << 6))); ons.append(bool(on)); speeds.append(m["speed"])
                if a.bank:
                    bank.append(cv2.resize(rgb, (266, 140), interpolation=cv2.INTER_AREA))
                stack[:-1] = stack[1:]
                stack[-1] = obs
                steps += 1
                onroad += on
                best = max(best, m["race_com"])
                since += 1
                while m["race_com"] > ckpts[ci]:
                    ci += 1
                    since = 0
                laps = float(np.clip(best - 1.0, 0, 3))
                vid.add(rgb, obs, steer, drift, fire, laps, steps / 15)
                if m["race_com"] >= 4.0 or m["stage"] == 4 or laps >= a.laps_target:
                    end = "finished"
                    break
                if since > NO_PROGRESS_STEPS and resets < a.resets:
                    # Mario Kart has no rescue button: back up for 1.5 s, steering away from the last turn, then go on
                    back = -1.0 if steer > 0 else 1.0
                    for _ in range(22):
                        conn.send(("step", back, False, False, False, True))
                        _, fb, m = recv(conn)
                        rgb = frame(fb); obs, on = masker(rgb)
                        stack[:-1] = stack[1:]; stack[-1] = obs
                        vid.add(rgb, obs, back, False, False, laps, steps / 15)
                        steps += 1
                    resets += 1; reset_at.append(round(laps, 2)); since = 0
                    continue
                if since > NO_PROGRESS_STEPS:
                    end = "stuck"
                    break
            vid.close()
            if masker.hud is not None:
                vis = np.concatenate([rgb, np.where(masker.hud[..., None], np.array([255, 0, 255], np.uint8), rgb),
                                      masker.clean(rgb)], 1)
                cv2.imwrite(str(out / f"hud_end_{track}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            offs, ons = np.array(offs, bool), np.array(ons, bool)
            if a.bank and bank:
                Path(a.bank).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(a.bank) / f"mkwl_{track}_{a.mask}{'_swerve' if a.swerve else ''}.npz",
                                    rgb=np.stack(bank), on_road=~offs, speed=np.array(speeds, np.float32))
            pm = masker.pm
            if getattr(pm, "v10", False) and 0 in pm.ovl and "ov" in pm.ovl[0]:
                small = cv2.resize(rgb, (266, 140), interpolation=cv2.INTER_AREA); ov = pm.ovl[0]["ov"]
                vis = np.concatenate([small, np.where(ov[..., None], np.array([255, 0, 255], np.uint8), small), __import__("road_mask_v10").clean(small, ov)], 1)
                cv2.imwrite(str(out / f"overlay_end_{track}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            res = dict(track=track, mask=a.mask, hud=a.hud, laps=round(laps, 3), finished=int(end == "finished"),
                       game_offroad=round(float(offs.mean()), 3) if len(offs) else None,
                       agree_on=round(float(ons[~offs].mean()), 3) if (~offs).any() else None,
                       agree_off=round(float((~ons[offs]).mean()), 3) if offs.any() else None,
                       end=end, resets=resets, reset_at=reset_at, steps=steps, race_time_s=round(steps / 15, 1), checkpoints=ci,
                       mask_onroad=round(onroad / max(1, steps), 3), wall_s=round(time.time() - t0, 1))
            (out / f"{track}.json").write_text(json.dumps(res))
            print(json.dumps(res), flush=True)
    finally:
        try:
            conn.send(("quit",))
        except Exception:
            pass
        time.sleep(2)
        if proc.poll() is None:
            proc.kill()


if __name__ == "__main__":
    main()
