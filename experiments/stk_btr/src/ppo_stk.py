"""PPO driver on the road-mask input (same observation, reward, tracks setup and mask augmentation as the BTR run),
with continuous steering so the driving can be smooth.

Actor: one CNN trunk on the 4-frame mask stack (4 x 75 x 140), three action heads:
  steer  Gaussian on an unbounded value u, squashed steer = tanh(u) in [-1, 1] (log-prob corrected for the squash);
         the spread (log std) is a learned parameter
  drift  Bernoulli (a button)
  fire   Bernoulli (a button)
Critic: value head on the same trunk. The advantage (GAE) raises the probability of actions that did better than
the critic expected and lowers the others; driving uses the Gaussian's mean (deterministic, smooth).
Smoothness: reward -= --smooth * |steer_t - steer_t-1| (per env, from the second step of an episode).

  SUPERTUXKART_ASSETS_DIR=<pv3_tracks> GALLIUM_DRIVER=d3d12 KB_MASK=v11 python ppo_stk.py \
      --track @<runs/ppo/tracks.txt> --steps 2000000 --name PPO_STK_pv3_v11_s0
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from stk_env import OBS_H, OBS_W, FRAMESTACK  # noqa: E402


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(FRAMESTACK, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                                  nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, FRAMESTACK, OBS_H, OBS_W)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n, 512), nn.ReLU())
        self.mu, self.btn, self.v = nn.Linear(512, 1), nn.Linear(512, 2), nn.Linear(512, 1)
        self.log_std = nn.Parameter(torch.full((1,), -0.5))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, np.sqrt(2)); nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.mu.weight, 0.01); nn.init.orthogonal_(self.btn.weight, 0.01)
        nn.init.orthogonal_(self.v.weight, 1.0)
        with torch.no_grad():
            self.btn.bias[:] = torch.tensor([-2.0, -2.0])     # start with drift / fire mostly off

    def forward(self, x):
        h = self.fc(self.conv(x.float() / 255.0))
        return self.mu(h)[:, 0], self.btn(h), self.v(h)[:, 0]

    def dist(self, x):
        mu, logit, v = self(x)
        std = self.log_std.clamp(-3, 0.5).exp().expand_as(mu)
        return torch.distributions.Normal(mu, std), torch.distributions.Bernoulli(logits=logit), v


def logp_of(g, b, u, btn):
    """log-prob of pre-squash u and buttons, with the tanh correction"""
    lp = g.log_prob(u) - torch.log(1 - torch.tanh(u) ** 2 + 1e-6)
    return lp + b.log_prob(btn).sum(-1)


class RunningStd:
    """running std of the discounted return, to scale rewards (as SB3 VecNormalize)"""
    def __init__(self, n, gamma):
        self.ret = np.zeros(n); self.gamma = gamma; self.n = 1e-4; self.mean = 0.0; self.var = 1.0

    def __call__(self, r, done):
        self.ret = self.ret * self.gamma + r
        b = len(r); bm, bv = self.ret.mean(), self.ret.var()
        d = bm - self.mean; tot = self.n + b
        self.mean += d * b / tot
        self.var = (self.var * self.n + bv * b + d ** 2 * self.n * b / tot) / tot
        self.n = tot
        self.ret[done] = 0
        return r / np.sqrt(self.var + 1e-8)


def act(net, obs, device, deterministic=False):
    with torch.no_grad():
        g, b, v = net.dist(torch.as_tensor(obs, device=device))
        if deterministic:
            u = g.mean; btn = (b.probs > 0.5).float()
        else:
            u = g.sample(); btn = b.sample()
        return u, btn, logp_of(g, b, u, btn), v


def load_policy(path, device):
    net = Net().to(device); net.load_state_dict(torch.load(path, map_location=device)); net.eval()

    def policy(obs):
        u, btn, _, _ = act(net, obs[None], device, deterministic=True)
        return np.array([float(torch.tanh(u)[0]), float(btn[0, 0]), float(btn[0, 1])], np.float32)
    return policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=2_000_000); ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--rollout", type=int, default=256); ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=512); ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.995); ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2); ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--vf", type=float, default=0.5); ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--laps", type=int, default=3); ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--offroad_penalty", type=float, default=0.02); ap.add_argument("--offroad_max_s", type=float, default=6.0)
    ap.add_argument("--augment", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=250_000)
    ap.add_argument("--run_dir", default=str(HERE.parent / "runs"))
    a = ap.parse_args()
    out = Path(a.run_dir) / a.name; out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(dict(vars(a), algo="ppo", obs="road_mask",
                                                   mask=os.environ.get("KB_MASK", "v9"),
                                                   speed_cap=float(os.environ.get("KB_SPEED_CAP", 0))), indent=1))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda")
    from depth_da import make_vec_env
    env = make_vec_env(a.envs, seed=a.seed, device=device, track=a.track, laps=a.laps, num_kart=1,
                       difficulty=a.difficulty, reverse=False, obs="road_mask", offroad_penalty=a.offroad_penalty,
                       offroad_max_s=a.offroad_max_s, augment_masks=bool(a.augment))
    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    norm = RunningStd(a.envs, a.gamma)
    N, T = a.envs, a.rollout
    obs, _ = env.reset()
    prev_steer = np.zeros(N); first = np.ones(N, bool)
    B = dict(obs=np.zeros((T, N, FRAMESTACK, OBS_H, OBS_W), np.uint8), u=np.zeros((T, N), np.float32),
             btn=np.zeros((T, N, 2), np.float32), logp=np.zeros((T, N), np.float32), v=np.zeros((T, N), np.float32),
             r=np.zeros((T, N), np.float32), done=np.zeros((T, N), np.float32))
    logf = open(out / "episodes.csv", "a", newline=""); lw = csv.writer(logf)
    lw.writerow(["step", "track", "ret", "laps", "finished", "offroad_frac", "steer_change"])
    eps, dsteer, step, t0, next_save = [], [], 0, time.time(), a.save_every
    ep_ds = np.zeros(N); ep_n = np.zeros(N)
    while step < a.steps:
        for t in range(T):
            u, btn, lp, v = act(net, obs, device)
            steer = torch.tanh(u).cpu().numpy(); btnn = btn.cpu().numpy()
            acts = np.concatenate([steer[:, None], btnn], 1)
            nobs, r, d, tr, info = env.step(acts)
            ch = np.abs(steer - prev_steer) * (~first)
            ep_ds += ch; ep_n += ~first
            r = r - a.smooth * ch
            # truncated episodes: bootstrap with the value of the final state
            if tr.any():
                with torch.no_grad():
                    vf = net(torch.as_tensor(info["final_observation"][tr], device=device))[2].cpu().numpy()
                r = r.astype(np.float64); r[tr] += a.gamma * vf * np.sqrt(norm.var + 1e-8)
            end = d | tr
            B["obs"][t] = obs; B["u"][t] = u.cpu().numpy(); B["btn"][t] = btnn; B["logp"][t] = lp.cpu().numpy()
            B["v"][t] = v.cpu().numpy(); B["r"][t] = norm(np.asarray(r, np.float64), end); B["done"][t] = end
            prev_steer = steer; first = end.copy()
            for i in np.flatnonzero(end):
                e = info["episode"][i]
                if e:
                    sc = ep_ds[i] / max(ep_n[i], 1)
                    eps.append(dict(e, steer_change=sc)); dsteer.append(sc)
                    lw.writerow([step, e["track"], round(e["ret"], 2), round(e["completion"], 3), int(e["finished"]),
                                 round(e.get("offroad_frac", 0), 3), round(sc, 4)])
                ep_ds[i] = 0; ep_n[i] = 0
            obs = nobs; step += N
        # GAE
        with torch.no_grad():
            nv = net(torch.as_tensor(obs, device=device))[2].cpu().numpy()
        adv = np.zeros((T, N), np.float32); last = 0
        for t in reversed(range(T)):
            nxt = nv if t == T - 1 else B["v"][t + 1]
            nonterm = 1 - B["done"][t]
            delta = B["r"][t] + a.gamma * nxt * nonterm - B["v"][t]
            last = delta + a.gamma * a.lam * nonterm * last
            adv[t] = last
        ret = adv + B["v"]
        flat = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), device=device)
        O, U, BT, LP, A, R = flat(B["obs"]), flat(B["u"]), flat(B["btn"]), flat(B["logp"]), flat(adv), flat(ret)
        stats = []
        for _ in range(a.epochs):
            perm = torch.randperm(T * N, device=device)
            for k in range(0, T * N, a.mb):
                i = perm[k:k + a.mb]
                g, b, v = net.dist(O[i])
                lp = logp_of(g, b, U[i], BT[i]); ratio = (lp - LP[i]).exp()
                ad = (A[i] - A[i].mean()) / (A[i].std() + 1e-8)
                pl = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                vl = F.mse_loss(v, R[i])
                ent = g.entropy().mean() + b.entropy().sum(-1).mean()
                loss = pl + a.vf * vl - a.ent * ent
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
                stats.append([pl.item(), vl.item(), ent.item(), ((ratio - 1).abs() > a.clip).float().mean().item()])
        s = np.mean(stats, 0); r20 = eps[-40:]
        sps = step / (time.time() - t0)
        msg = (f"step {step:9d} | eps {len(eps):5d} | laps {np.mean([e['completion'] for e in r20]) if r20 else 0:4.2f} | "
               f"finish {np.mean([e['finished'] for e in r20]) if r20 else 0:4.2f} | offroad "
               f"{np.mean([e.get('offroad_frac', 0) for e in r20]) if r20 else 0:4.2f} | dsteer "
               f"{np.mean(dsteer[-40:]) if dsteer else 0:5.3f} | std {net.log_std.exp().item():4.2f} | pl {s[0]:+.3f} "
               f"vl {s[1]:.3f} ent {s[2]:+.2f} clip {s[3]:.2f} | {sps:4.0f} steps/s | agree {env.onroad_agreement():.3f}")
        print(msg, flush=True); logf.flush()
        if step >= next_save or step >= a.steps:
            torch.save(net.state_dict(), out / f"ppo_{step // 1000}k.pt"); torch.save(net.state_dict(), out / "ppo_last.pt")
            next_save += a.save_every
    env.close()
    os._exit(0)


if __name__ == "__main__":
    main()
