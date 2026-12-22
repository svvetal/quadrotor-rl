"""Figures for the README and the project page, drawn from results/ and runs/*/eval_log.csv.

    python scripts/showcase/make_figures.py      # writes docs/figures/*.svg
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTE, LINE = "#1b1f24", "#57606a", "#dfe3e8"
GREY, ORANGE, BLUE, GREEN = "#6b7280", "#d9822b", "#1f6feb", "#0f8a6d"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": INK,
    "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "grid.color": LINE, "grid.linewidth": .8, "svg.fonttype": "path", "svg.hashsalt": "quadrl", "ytick.major.size": 0,
    "xtick.major.size": 0, "lines.linewidth": 2, "figure.facecolor": "white"})
NAMES = {"cascaded_pd": "Cascaded PD", "cascaded_pid": "PD + integral", "l1_adaptive": "L1 adaptive",
         "neural_fly": "Neural-Fly-style", "ppo_ctbr_s0": "PPO, fixed physics", "ppo_ctbr_dr_s0": "PPO, randomised physics",
         "ppo_ctbr_l1_s0": "PPO + L1 input", "ppo_ctbr_rma_s0": "RMA teacher (sees true physics)",
         "ppo_ctbr_rma_student_s0": "RMA student (history only)"}


def load(n):
    return json.loads((ROOT / "results" / "robustness" / f"{n}.json").read_text())


def save(fig, n):
    fig.savefig(OUT / f"{n}.svg", bbox_inches="tight", pad_inches=.12, metadata={"Date": None})
    plt.close(fig)


def robustness():
    m = load("montecarlo")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, gridspec_kw={"wspace": .08})
    for y, (k, lab) in enumerate(NAMES.items()):
        s = m[k]["all"]
        c = GREY if y < 4 else BLUE
        fill = c if k != "ppo_ctbr_rma_s0" else "white"
        lo, hi = s["crash_ci95"]
        ax[0].plot([100 * lo, 100 * hi], [y, y], color=c, lw=2.5, alpha=.45, solid_capstyle="round")
        ax[0].plot(100 * s["crash_rate"], y, "o", ms=9, mfc=fill, mec=c, mew=2)
        ax[0].text(100 * hi + 1.2, y, f"{100 * s['crash_rate']:.1f}%", va="center", fontsize=10.5)
        a, b, d = (100 * v for v in s["rmse_completed_q25_q50_q75"])
        ax[1].plot([a, d], [y, y], color=c, lw=2.5, alpha=.45, solid_capstyle="round")
        ax[1].plot(b, y, "o", ms=9, mfc=fill, mec=c, mew=2)
        ax[1].text(d + .8, y, f"{b:.1f} cm", va="center", fontsize=10.5)
    ax[0].set_yticks(range(len(NAMES)), NAMES.values())
    ax[0].invert_yaxis()
    ax[0].set_title("Flights that crashed")
    ax[1].set_title("Tracking error of completed flights")
    ax[0].set_xlabel("crash rate (%), bar = 95% confidence interval")
    ax[1].set_xlabel("position RMSE (cm), dot = median, bar = middle half")
    ax[0].set_xlim(0, 52)
    ax[1].set_xlim(0, 44)
    for a in ax:
        a.grid(axis="x")
        a.axhline(3.5, color=MUTE, lw=.8, ls=(0, (3, 3)))
    ax[1].text(43.5, 3.32, "classical", ha="right", va="bottom", color=GREY, fontweight="bold")
    ax[1].text(43.5, 3.72, "learned", ha="right", va="top", color=BLUE, fontweight="bold")
    save(fig, "robustness")


def payload():
    d = load("sweeps")["mass"]
    sel = [("cascaded_pd", GREY, "-"), ("l1_adaptive", ORANGE, "-"), ("ppo_ctbr_l1_s0", GREEN, "-"),
           ("ppo_ctbr_rma_student_s0", BLUE, "-")]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": .2})
    for a in ax:
        a.axvspan(.85, 1.25, color="#eef3fb", lw=0)
        a.grid(axis="y")
        a.set_xlabel("true mass / mass the controller was designed for")
    for k, c, ls in sel:
        x = [float(v) for v in d[k]]
        ax[0].plot(x, [100 * s["crash_rate"] for s in d[k].values()], color=c, marker="o", ms=4.5, label=NAMES[k])
        keep = [(v, 100 * s["rmse_completed_q25_q50_q75"][1]) for v, s in zip(x, d[k].values()) if s["crash_rate"] < .5]
        ax[1].plot(*zip(*keep), color=c, marker="o", ms=4.5)
    ax[0].set_title("Crash rate (%)")
    ax[1].set_title("Median tracking error (cm)")
    ax[0].text(1.05, 66, "training range", ha="center", color=MUTE, fontsize=10)
    ax[0].set_ylim(0, 72)
    ax[1].set_ylim(0, 65)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, 1.08))
    save(fig, "payload_sweep")


def pickup():
    d = load("pickup")
    f, dt = d["figure8"], d["dt"] * 2
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw={"hspace": .32})
    sel = [("cascaded_pd", GREY), ("l1_adaptive", ORANGE), ("ppo_ctbr_rma_student_s0", BLUE)]
    for a in ax:
        a.axvspan(d["t_pick"], d["t_drop"], color="#f5efe6", lw=0)
        a.grid(axis="y")
    for k, c in sel:
        e = 100 * np.array(f[k]["mean_error"])
        t = np.arange(len(e)) * dt
        ax[0].plot(t[t >= 2], e[t >= 2], color=c, label=NAMES[k])
    ax[0].legend(frameon=False, loc="upper right", fontsize=10)
    ax[0].set_title("Tracking error (cm), mean of 50 figure-8 flights")
    ax[0].text(6.5, 40.5, "25% payload attached", ha="center", va="top", color="#7a5a34")
    ax[0].set_ylim(0, 42)
    zt, zh = (np.array(f["ppo_ctbr_rma_student_s0"][k]) for k in ("z_teacher", "z_hat"))
    t = np.arange(len(zt)) * dt
    i0 = (t > 3) & (t < 4)
    i1 = (t > 7) & (t < 9)
    dims = np.argsort(-np.abs(zt[i1].mean(0) - zt[i0].mean(0)))[:3]
    for j, c in zip(dims, [BLUE, GREEN, ORANGE]):
        ax[1].plot(t[t >= 2], zt[t >= 2, j], color=c, lw=1.3, ls=(0, (4, 2)))
        ax[1].plot(t[t >= 2], zh[t >= 2, j], color=c)
    ax[1].plot([], [], color=INK, label="student estimate from history")
    ax[1].plot([], [], color=INK, lw=1.3, ls=(0, (4, 2)), label="teacher latent from true physics")
    ax[1].legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(.5, -.18), fontsize=10)
    ax[1].set_title("Adaptation latent: the three components that move most")
    ax[1].set_xlabel("time (s)", labelpad=2, loc="right")
    ax[1].set_xlim(2, 13)
    save(fig, "payload_pickup")
    # settling time of the estimate after the mass step
    for name, a, b, lo, hi in [("attach", 4, 9, i0, i1)]:
        z0, z1 = zh[lo].mean(0), zh[hi].mean(0)
        prog = (zh - z0) @ (z1 - z0) / np.sum((z1 - z0) ** 2)
        print(name, "latent reaches 90% after", round(float(t[(t >= a) & (prog > .9)][0] - a), 2), "s")


def race():
    from race_video import race_series
    from matplotlib.collections import LineCollection
    s, ref, gates = race_series(ROOT / "runs" / "race_ppo_ctbr_s0")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.7), gridspec_kw={"wspace": .04})
    for a, (_, P, _), title in zip(ax, s, ["PPO racer: 3.88 s per lap", "Spline + cascaded PD: 5.93 s per lap"]):
        v = np.linalg.norm(np.diff(P, axis=0), axis=1) / .01
        n = len(P) // 2
        seg = np.stack([P[n:-1, :2], P[n + 1:, :2]], 1)
        lc = LineCollection(seg, array=v[n:], cmap="Blues", clim=(-1.5, 7), lw=4, capstyle="round")
        a.add_collection(lc)
        for g, yaw in gates:
            o = .5 * np.array([-np.sin(yaw), np.cos(yaw)])
            a.plot(*np.stack([g[:2] - o, g[:2] + o]).T, color="#c98a00", lw=3.5, solid_capstyle="round")
        a.set_aspect("equal")
        a.set_xlim(-3.4, 3.4)
        a.set_ylim(-3.4, 3.8)
        a.axis("off")
        a.set_title(title, loc="center")
        a.text(-.15, 1.15, f"top speed {v[n:].max():.1f} m/s\nmean speed {v[n:].mean():.1f} m/s", ha="center", va="center", color=MUTE)
        print(title, "second lap: top", v[n:].max(), "mean", v[n:].mean(), "path", v[n:].sum() * .01)
    lc.set_clim(-1.5, 7)
    cb = fig.colorbar(lc, ax=ax, orientation="horizontal", fraction=.045, pad=.02, aspect=40, boundaries=np.linspace(0, 7, 100), ticks=range(0, 8))
    cb.outline.set_visible(False)
    cb.set_label("speed (m/s), second lap seen from above; gates in yellow")
    save(fig, "race_lines")


def learning():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, gridspec_kw={"wspace": .06})
    for a, act, title in [(ax[0], "srt", "Policy commands four rotor thrusts"), (ax[1], "ctbr", "Policy commands thrust + body rates")]:
        for k, c, lab in [("dr", GREY, "randomised physics only"), ("l1", GREEN, "+ L1 disturbance input"), ("rma", BLUE, "+ RMA teacher latent")]:
            L = np.genfromtxt(ROOT / "runs" / f"ppo_{act}_{k}_s0" / "eval_log.csv", delimiter=",", skip_header=1)
            a.plot(L[:, 0] / 1e6, np.minimum.accumulate(L[:, 2]), color=c, label=lab)
            a.plot(L[:, 0] / 1e6, L[:, 2], color=c, lw=.8, alpha=.35)
        a.set_yscale("log")
        a.set_title(title)
        a.grid(axis="y")
        a.set_xlabel("training steps (millions)")
        a.set_yticks([.1, .2, .5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
        a.minorticks_off()
    ax[0].set_ylabel("validation score, lower is better")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.08))
    save(fig, "learning_curves")


def rewards():
    """The two ideas behind the rewards: staying close pays every step, and discounting makes speed pay."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": .22})
    e = np.linspace(0, 2, 50)
    ax[0].axhspan(0, 1.3, color="#eef6f3", lw=0)
    ax[0].axhspan(-3.3, 0, color="#fbf0ee", lw=0)
    ax[0].plot(e, 1 - 2 * e, color=BLUE)
    ax[0].plot(.5, 0, "o", color=BLUE, ms=8)
    ax[0].text(.56, .32, "0.5 m: the step earns nothing", fontsize=10.5)
    ax[0].plot(2, -3, "X", color="#c62f2f", ms=10)
    ax[0].text(1.92, -3.02, "2 m: crash, 20 more lost", ha="right", va="center", fontsize=10.5)
    ax[0].set(xlim=(0, 2.05), ylim=(-3.3, 1.3), xlabel="distance from the path (m)", title="Tracking: reward for one step")
    t = np.linspace(0, 1.5, 100)
    ax[1].plot(t, 5 * .99 ** (100 * t), color=BLUE)
    for lap, c, lab in [(3.8846, BLUE, "PPO racer"), (5.9317, GREY, "spline + PD")]:
        x = lap / 7
        y = 5 * .99 ** (100 * x)
        ax[1].plot([x, x], [0, y], color=c, lw=1.2, ls=(0, (4, 3)))
        ax[1].plot(x, y, "o", color=c, ms=8)
        ax[1].text(x + .04, y + .12, f"{lab}: {x:.2f} s, worth {y:.1f}", fontsize=10.5)
    ax[1].set(xlim=(0, 1.5), ylim=(0, 5.3), xlabel="time until the next gate (s)", title="Racing: value now of the next gate bonus")
    for a in ax:
        a.grid(axis="y")
    save(fig, "rewards")


if __name__ == "__main__":
    for f in (robustness, payload, pickup, race, learning, rewards):
        f()
