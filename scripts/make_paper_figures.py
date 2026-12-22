"""Vector figures for paper/corl/report.tex, drawn from results/robustness/*.json and runs/*/eval_log.csv.

    python scripts/make_paper_figures.py      # writes paper/corl/figures/fig_*.pdf
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "paper" / "corl" / "figures"
W = 5.5
GREY, ORANGE, BLUE, GREEN, MUTE = "#6b7280", "#c8741a", "#1f5fc4", "#0f8a6d", "#555b63"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .6, "axes.titlelocation": "left", "axes.axisbelow": True, "grid.color": "#e3e6ea",
    "grid.linewidth": .5, "lines.linewidth": 1.3, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "legend.frameon": False})
GROUPS = [("Classical", GREY, [("Cascaded PD", "cascaded_pd"), ("PD + integral", "cascaded_pid"),
                               ("$\\mathcal{L}_1$ adaptive", "l1_adaptive"), ("Neural-Fly-style", "neural_fly")]),
          ("Fixed physics", "#8fb3e6", [("PPO, rates", "ppo_ctbr_s0"), ("SAC, rotors", "sac_srt_s0")]),
          ("DR", BLUE, [("PPO, rates", "ppo_ctbr_dr_s0"), ("PPO, rotors", "ppo_srt_dr_s0"), ("SAC, rotors", "sac_srt_dr_s0")]),
          ("DR + $\\mathcal{L}_1$ input", GREEN, [("PPO, rates", "ppo_ctbr_l1_s0"), ("PPO, rotors", "ppo_srt_l1_s0"),
                                                 ("SAC, rotors", "sac_srt_l1_s0")]),
          ("RMA teacher$^\\dagger$", ORANGE, [("PPO, rates", "ppo_ctbr_rma_s0"), ("PPO, rotors", "ppo_srt_rma_s0")]),
          ("RMA student", ORANGE, [("PPO, rates", "ppo_ctbr_rma_student_s0"), ("PPO, rotors", "ppo_srt_rma_student_s0")])]


def load(n):
    return json.loads((ROOT / "results" / "robustness" / f"{n}.json").read_text())


def save(fig, n):
    fig.savefig(OUT / f"fig_{n}.pdf", bbox_inches="tight", pad_inches=.02, metadata={"CreationDate": None})
    plt.close(fig)


def main_result():
    m = load("montecarlo")
    fig, ax = plt.subplots(1, 2, figsize=(W, 3.75), sharey=True, gridspec_kw={"wspace": .07})
    y, ticks, labs = 0, [], []
    for g, c, rows in GROUPS:
        y0 = y
        for lab, k in rows:
            s = m[k]["all"]
            hollow = "teacher" in g
            for a, mid, lo, hi in [(ax[0], 100 * s["crash_rate"], *(100 * v for v in s["crash_ci95"])),
                                   (ax[1], *(100 * s["rmse_completed_q25_q50_q75"][i] for i in (1, 0, 2)))]:
                a.plot([lo, hi], [y, y], color=c, lw=1.8, alpha=.5, solid_capstyle="round")
                a.plot(mid, y, "o", ms=4.6, mfc="white" if hollow else c, mec=c, mew=1.1)
                a.text(hi + 1, y, f"{mid:.1f}", va="center", fontsize=7)
            ticks.append(y)
            labs.append(lab)
            y += 1
        ax[0].text(-.44, (y0 + y - 1) / 2, g, transform=ax[0].get_yaxis_transform(), ha="right", va="center", fontsize=7.8, color=c if c != "#8fb3e6" else "#4d7cc0", fontweight="bold")
        y += .55
        if g != "RMA student":
            for a in ax:
                a.axhline(y - .78, color="#c9ced5", lw=.5)
    ax[0].set_yticks(ticks, labs)
    ax[0].set_ylim(y - .9, -.7)
    ax[0].set_xlim(0, 52)
    ax[1].set_xlim(0, 45)
    ax[0].set_xlabel("crash rate (%), 95% interval")
    ax[1].set_xlabel("RMSE of completed flights (cm), quartiles")
    for a, t in zip(ax, "ab"):
        a.grid(axis="x")
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
        a.set_title(f"({t})")
    save(fig, "main")


def sweeps():
    d = load("sweeps")
    sel = [("cascaded_pd", GREY, "o", "Cascaded PD"), ("l1_adaptive", ORANGE, "s", "$\\mathcal{L}_1$ adaptive"),
           ("ppo_ctbr_l1_s0", GREEN, "^", "PPO + $\\mathcal{L}_1$ input"), ("ppo_ctbr_rma_student_s0", BLUE, "D", "RMA student")]
    fig, ax = plt.subplots(1, 3, figsize=(W, 1.75), gridspec_kw={"wspace": .36})
    for k, c, mk, lab in sel:
        kw = dict(color=c, marker=mk, ms=2.8, label=lab)
        x = np.array([float(v) for v in d["mass"][k]])
        s = list(d["mass"][k].values())
        ax[0].plot(x, [100 * v["crash_rate"] for v in s], **kw)
        ok = [i for i, v in enumerate(s) if v["crash_rate"] < .5]
        ax[1].plot(x[ok], [100 * s[i]["rmse_completed_q25_q50_q75"][1] for i in ok], **kw)
        ax[2].plot([10 * int(v) for v in d["delay"][k]], [100 * v["crash_rate"] for v in d["delay"][k].values()], **kw)
    for a in ax[:2]:
        a.axvspan(.85, 1.25, color="#eef2f8", lw=0)
        a.set_xticks([.8, 1, 1.2, 1.4, 1.6])
        a.set_xlim(.77, 1.63)
        a.set_xlabel("mass / nominal mass")
    ax[2].axvspan(0, 20, color="#eef2f8", lw=0)
    ax[2].set_xlabel("command delay (ms)")
    ax[2].set_ylim(-.4, 15)
    ax[0].set_ylim(0, 72)
    ax[1].set_ylim(0, 65)
    for a, t in zip(ax, ["(a) crash rate (%)", "(b) median RMSE (cm)", "(c) crash rate (%)"]):
        a.set_title(t)
        a.grid(axis="y")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(.5, 1.14), handlelength=1.8)
    save(fig, "sweeps")


def payload():
    d = load("pickup")
    f, dt = d["figure8"], d["dt"] * 2
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.9), gridspec_kw={"wspace": .24})
    for k, c, lab in [("cascaded_pd", GREY, "Cascaded PD"), ("l1_adaptive", ORANGE, "$\\mathcal{L}_1$ adaptive"),
                      ("ppo_ctbr_rma_student_s0", BLUE, "RMA student")]:
        e = 100 * np.array(f[k]["mean_error"])
        t = np.arange(len(e)) * dt
        ax[0].plot(t[t >= 2], e[t >= 2], color=c, label=lab)
    zt, zh = (np.array(f["ppo_ctbr_rma_student_s0"][k]) for k in ("z_teacher", "z_hat"))
    t = np.arange(len(zt)) * dt
    move = np.abs(zt[(t > 7) & (t < 9)].mean(0) - zt[(t > 3) & (t < 4)].mean(0))
    for j, c in zip(np.argsort(-move)[:3], [BLUE, GREEN, ORANGE]):
        ax[1].plot(t[t >= 2], zt[t >= 2, j], color=c, lw=.8, ls=(0, (4, 2)))
        ax[1].plot(t[t >= 2], zh[t >= 2, j], color=c, lw=1.1)
    ax[1].plot([], [], color="k", lw=1.1, label="student $\\hat z$")
    ax[1].plot([], [], color="k", lw=.8, ls=(0, (4, 2)), label="teacher $z$")
    for a, title in zip(ax, ["(a) tracking error (cm)", "(b) three latent components"]):
        a.axvspan(d["t_pick"], d["t_drop"], color="#f4eee4", lw=0)
        a.set_title(title)
        a.set_xlabel("time (s)")
        a.set_xlim(2, 13)
        a.grid(axis="y")
    ax[0].set_ylim(0, 44)
    ax[0].text(6.5, 41, "payload attached", ha="center", va="center", fontsize=7, color="#7a5a34")
    for x, y, lab, c in [(7.0, 27.5, "Cascaded PD", GREY), (6.7, 12.2, "$\\mathcal{L}_1$ adaptive", ORANGE), (11.5, 14.5, "RMA student", BLUE)]:
        ax[0].text(x, y, lab, color=c, ha="center", va="center", fontsize=7.5)
    ax[1].set_ylim(-.33, .5)
    ax[1].legend(loc="upper right", ncol=2, fontsize=7, handlelength=1.8)
    save(fig, "payload")


def learning():
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.8), sharey=True, gridspec_kw={"wspace": .08})
    for a, act, title in [(ax[0], "srt", "(a) four rotor thrusts"), (ax[1], "ctbr", "(b) thrust + body rates")]:
        for k, c, lab in [("dr", GREY, "PPO, DR only"), ("l1", GREEN, "PPO, DR + $\\mathcal{L}_1$ input"), ("rma", ORANGE, "RMA teacher")]:
            L = np.genfromtxt(ROOT / "runs" / f"ppo_{act}_{k}_s0" / "eval_log.csv", delimiter=",", skip_header=1)
            a.plot(L[:, 0] / 1e6, np.minimum.accumulate(L[:, 2]), color=c, label=lab)
            a.plot(L[:, 0] / 1e6, L[:, 2], color=c, lw=.5, alpha=.45)
        a.set_yscale("log")
        a.set_title(title)
        a.set_xlabel("environment steps (millions)")
        a.set_yticks([.1, .2, .5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"])
        a.minorticks_off()
        a.grid(axis="y")
    ax[0].set_ylabel("validation score")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.13))
    save(fig, "learning")


def race():
    from race_video import race_series
    s, _, gates = race_series(ROOT / "runs" / "race_ppo_ctbr_s0")
    r = load("race")["racers"]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.0), gridspec_kw={"wspace": .1, "width_ratios": [1, 1, .95]})
    for a, (_, P, _), title in zip(ax, s, ["(a) PPO, 3.88 s/lap", "(b) spline + PD, 5.93 s/lap"]):
        v = np.linalg.norm(np.diff(P, axis=0), axis=1) / .01
        n = len(P) // 2
        lc = LineCollection(np.stack([P[n:-1, :2], P[n + 1:, :2]], 1), array=v[n:], cmap="Blues", clim=(-1.5, 7), lw=2.6, capstyle="round")
        a.add_collection(lc)
        for g, yaw in gates:
            o = .5 * np.array([-np.sin(yaw), np.cos(yaw)])
            a.plot(*np.stack([g[:2] - o, g[:2] + o]).T, color="#c98a00", lw=2, solid_capstyle="round")
        a.set(aspect="equal", xlim=(-3.3, 3.3), ylim=(-3.3, 3.7), title=title)
        a.axis("off")
    cb = fig.colorbar(lc, ax=ax[:2], orientation="horizontal", fraction=.05, pad=.02, aspect=32, boundaries=np.linspace(0, 7, 90), ticks=range(8))
    cb.outline.set_visible(False)
    cb.set_label("speed (m/s)")
    rows = [("PPO, rates", "race_ppo_ctbr_s0"), ("PPO, rotors", "race_ppo_srt_s0"), ("spline, fast", "spline_pd_0.85"), ("spline, slow", "spline_pd_1.0")]
    a = ax[2]
    pos = a.get_position()
    a.set_position([pos.x0 + .12, pos.y0 + .1, pos.width - .08, pos.height - .1])
    for i, (lab, k) in enumerate(rows):
        f = 100 * r[k]["random_physics"]["finish_rate"]
        a.barh(i, f, height=.55, color=BLUE if i < 2 else GREY)
        a.text(f + 2, i, f"{f:.0f}%", va="center", fontsize=7)
    a.set_yticks(range(4), [x[0] for x in rows])
    a.invert_yaxis()
    a.set_xlim(0, 122)
    a.set_xticks([0, 50, 100])
    a.set_xlabel("races finished (%)")
    a.set_title("(c) random physics")
    a.tick_params(axis="y", length=0)
    save(fig, "race")


if __name__ == "__main__":
    for f in (main_result, sweeps, payload, learning, race):
        f()
