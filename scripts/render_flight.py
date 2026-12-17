"""Render a 3D flight video (matplotlib -> mp4) comparing controllers on one task and condition.

    python scripts/render_flight.py --task helix --cond dr_random --runs runs/ppo_ctbr_rma_student_s0 \
        --baselines l1_adaptive --out results/videos/helix_dr.mp4
    python scripts/render_flight.py --race runs/race_ppo_ctbr_s0 --out results/videos/race.mp4

Each drone is drawn as a body-frame cross (arms) with its trail; the reference is dashed.
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from quadrl.controllers import BASELINES  # noqa: E402
from quadrl.dynamics import NOM  # noqa: E402
from quadrl.evaluate import make_eval_env, run  # noqa: E402
from quadrl.rotations import qtoR  # noqa: E402

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
ARM_VIS = 0.12  # drawn arm length (m), exaggerated so the attitude is visible


def rollout_tracking(task, cond, runs, baselines, seed):
    from evaluate_policies import load  # noqa: PLC0415
    out = []
    for b in baselines:
        env = make_eval_env(task, cond, seed=seed)
        r = run(env, None, controller=BASELINES[b](env.num_envs), record=True)
        out.append((b, r))
    for rd in runs:
        act, obs, hl, action = load(pathlib.Path(rd))
        env = make_eval_env(task, cond, obs=obs, hist_len=hl, action=action, seed=seed)
        out.append((pathlib.Path(rd).name, run(env, act, record=True)))
    return out


def arms(p, q):
    R = qtoR(q)
    a = ARM_VIS / np.sqrt(2)
    tips = np.array([[a, a, 0], [-a, -a, 0], [a, -a, 0], [-a, a, 0]]) @ R.T + p
    return tips


def draw(series, ref, out, title, gates=None, stride=4, fps=25):
    fig = plt.figure(figsize=(7, 6), dpi=110)
    ax = fig.add_subplot(projection="3d")
    allp = np.concatenate([ref] + [s[1] for s in series], 0)
    lo, hi = np.nanmin(allp, 0) - 0.3, np.nanmax(allp, 0) + 0.3
    T = max(len(s[1]) for s in series)
    writer = FFMpegWriter(fps=fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(out), dpi=110):
        for k in range(0, T, stride):
            ax.cla()
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_zlim(lo[2], hi[2])
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_zlabel("z (m)")
            ax.set_title(f"{title}   t = {k * NOM.dt:4.1f} s", fontsize=10)
            ax.plot(*ref.T, "k--", lw=0.8, alpha=0.5, label="reference" if gates is None else None)
            if gates is not None:
                for g, yaw in gates:
                    th = np.linspace(0, 2 * np.pi, 40)
                    nrm = np.array([np.cos(yaw), np.sin(yaw), 0])
                    side = np.array([-nrm[1], nrm[0], 0])
                    ring = g + 0.5 * (np.cos(th)[:, None] * side + np.sin(th)[:, None] * np.array([0, 0, 1]))
                    ax.plot(*ring.T, color="orange", lw=1.5)
            for j, (name, P, Q) in enumerate(series):
                kk = min(k, len(P) - 1)
                c = COLORS[j % len(COLORS)]
                ax.plot(*P[max(0, kk - 150):kk + 1].T, color=c, lw=1.2, label=name)
                tips = arms(P[kk], Q[kk])
                ax.plot(*tips[[0, 1]].T, color=c, lw=2.5)
                ax.plot(*tips[[2, 3]].T, color=c, lw=2.5)
            ax.legend(loc="upper left", fontsize=8)
            writer.grab_frame()
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="helix")
    ap.add_argument("--cond", default="nominal")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--baselines", nargs="*", default=["cascaded_pd"])
    ap.add_argument("--race", default=None, help="race run dir: renders one lap race vs the spline baseline")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "scripts"))
    if a.race:
        from race_video import race_series  # noqa: PLC0415
        series, ref, gates = race_series(pathlib.Path(a.race))
        draw(series, ref, a.out, "gate racing", gates=gates)
        return
    res = rollout_tracking(a.task, a.cond, a.runs, a.baselines, a.seed)
    n_steps = int(a.seconds / NOM.dt)
    series = [(name, r["traj"]["p"][0, :n_steps], r["traj"]["q"][0, :n_steps]) for name, r in res]
    ref = res[0][1]["traj"]["p_d"][0, :n_steps]
    draw(series, ref, a.out, f"{a.task} / {a.cond}")


if __name__ == "__main__":
    main()
