"""Measure how much each reward term costs per step on real flights (random physics, 500 random paths).

    python scripts/reward_breakdown.py      # writes results/robustness/reward_terms.json
"""
import json

import numpy as np
import robustness_study as rs

from quadrl.env import EnvConfig

W = EnvConfig()


def terms(name):
    """Mean cost per step of each term over the steps before a crash, split at t = 2 s (take-off transient)."""
    acc = {"early": [], "steady": []}
    prev = {}

    def on_step(env, k):
        # called before step k: the state is the one reached by step k - 1
        if k == 0:
            prev["a"] = env.last_a.copy()
            return
        q = env.quad
        p_d, v_d, _ = env.traj.eval(env.t)
        a = env.last_a
        c = np.stack([W.w_pos * np.linalg.norm(q.p - p_d, axis=1), W.w_vel * np.linalg.norm(q.v - v_d, axis=1),
                      W.w_omega * np.linalg.norm(q.omega, axis=1), W.w_tilt * (1 - q.R[:, 2, 2]),
                      W.w_dact * np.sum((a - prev["a"]) ** 2, axis=1)], 1)
        prev["a"] = a.copy()
        acc["early" if k <= 200 else "steady"].append(c[~env.frozen])
    P = rs.sample_params(np.random.default_rng(rs.SEED), 500, rs.DR_RANGES, True)
    r = rs.fly(name, "random", P, rs.DR_WIND, on_step=on_step)
    keys = ["position", "velocity", "spin", "tilt", "action_change"]
    out = {k: dict(zip(keys, np.concatenate(v).mean(0).round(4).tolist())) for k, v in acc.items()}
    for v in out.values():
        v["reward_per_step"] = round(W.alive - sum(v.values()), 4)
    return dict(out, crash_rate=float(r["crash"].mean()))


if __name__ == "__main__":
    res = {n: terms(n) for n in ("ppo_ctbr_rma_student_s0", "ppo_ctbr_l1_s0", "ppo_ctbr_s0")}
    (rs.OUT / "reward_terms.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
