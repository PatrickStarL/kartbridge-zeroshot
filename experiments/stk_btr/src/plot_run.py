"""Training curves from runs/<run>/episodes.csv -> runs/<run>/curves.png

  python plot_run.py ../runs/BTR_STK_lighthouse_gray_k1_s0 [--window 100] [--ai_time 103]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = "#2a78d6"     # categorical slot 1
RAW = "#b9b8b2"        # recessive raw-episode dots
REF = "#52514e"        # reference line ink
TEXT2 = "#52514e"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"


def rolling(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    w = max(1, min(w, len(x)))
    c = np.cumsum(np.insert(x, 0, 0))
    out = np.empty(len(x))
    out[w - 1:] = (c[w:] - c[:-w]) / w
    for i in range(w - 1):           # growing window at the start
        out[i] = c[i + 1] / (i + 1)
    return out


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color="#0b0b0b")
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--window", type=int, default=100, help="rolling window in episodes")
    ap.add_argument("--ai_time", type=float, default=None, help="built-in AI race time reference (s); default from ai_reference.json")
    args = ap.parse_args()
    run = Path(args.run)
    if args.ai_time is None:
        import json
        track = json.loads((run / "args.json").read_text())["track"]
        # multi-track runs: evals.log race time is already % of AI time, so the reference line is 100
        args.ai_time = 100.0 if "," in track else json.loads((Path(__file__).parent / "ai_reference.json").read_text())[track]["ai_time"]
    rows = list(csv.DictReader(open(run / "episodes.csv")))
    if not rows:
        raise SystemExit("no episodes yet")
    f = lambda k: np.array([float(r[k]) for r in rows])
    step, comp, fin, ret, rt, stuck = f("step"), f("completion"), f("finished"), f("ret"), f("race_time"), f("stuck")
    o = np.argsort(step, kind="stable")
    step, comp, fin, ret, rt, stuck = (a[o] for a in (step, comp, fin, ret, rt, stuck))
    w = args.window

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), facecolor=SURFACE)
    fig.subplots_adjust(hspace=0.42, wspace=0.22, top=0.88)

    ax = axes[0, 0]
    ax.scatter(step, comp, s=4, color=RAW, linewidths=0)
    ax.plot(step, rolling(comp, w), color=SERIES, lw=2)
    ax.axhline(3, color=REF, lw=1, ls="--")
    ax.text(step[0], 3, " finish line (3 laps)", va="bottom", fontsize=8, color=TEXT2)
    style(ax, "Laps completed per episode", "laps")

    ax = axes[0, 1]
    ax.plot(step, rolling(fin, w), color=SERIES, lw=2)
    ax.set_ylim(-0.03, 1.03)
    style(ax, f"Finish rate (rolling {w} episodes)", "fraction finished")

    ax = axes[1, 0]
    ax.scatter(step, ret, s=4, color=RAW, linewidths=0)
    ax.plot(step, rolling(ret, w), color=SERIES, lw=2)
    style(ax, "Episode return", "return (max 35 solo)")
    ax.set_xlabel("environment steps (1/15 s each)", color=TEXT2, fontsize=9)

    ax = axes[1, 1]
    m = fin > 0
    if m.any():
        ax.scatter(step[m], rt[m], s=8, color=SERIES, linewidths=0)
        ax.axhline(args.ai_time, color=REF, lw=1, ls="--")
        ax.text(step[m][0], args.ai_time, f" built-in AI ≈ {args.ai_time:.0f} s", va="bottom", fontsize=8, color=TEXT2)
    else:
        ax.text(0.5, 0.5, "no finished races yet", transform=ax.transAxes, ha="center", va="center", color=TEXT2)
    ax.set_xlim(axes[0, 0].get_xlim())
    style(ax, "Race time of finished episodes", "seconds (lower is better)")
    ax.set_xlabel("environment steps (1/15 s each)", color=TEXT2, fontsize=9)

    last = slice(-w, None)
    fig.suptitle(f"{run.name}   ·   {len(rows)} episodes, {int(step[-1]):,} steps   ·   last {min(w, len(rows))}: "
                 f"{comp[last].mean():.2f} laps, finish {fin[last].mean():.0%}, stuck {stuck[last].mean():.0%}",
                 x=0.06, ha="left", fontsize=11, color="#0b0b0b")
    fig.savefig(run / "curves.png", dpi=130, facecolor=SURFACE)
    print(run / "curves.png")


if __name__ == "__main__":
    main()
