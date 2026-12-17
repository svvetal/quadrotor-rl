"""Helpers for rendering a race: one 2-lap rollout of the PPO racer and of the spline baseline."""
import json
import pathlib

import numpy as np
from stable_baselines3 import PPO

from quadrl.controllers import Cascaded
from quadrl.dynamics import NOM
from quadrl.racing import TRACK, RaceVecEnv, spline_through_gates

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _roll(env, step_fn):
    P, Q = [env.quad.p[0].copy()], [env.quad.q[0].copy()]
    for k in range(env.max_steps):
        _, _, done, _ = step_fn(k)
        P.append(env.quad.p[0].copy())
        Q.append(env.quad.q[0].copy())
        if done[0]:
            break
    return np.array(P), np.array(Q)


def race_series(run_dir: pathlib.Path):
    cfg = json.loads((run_dir / "config.json").read_text())
    model = PPO.load(run_dir / "best_model", device="cpu")
    env = RaceVecEnv(1, action=cfg["action"], laps=2, seed=5, auto_reset=False, random_start=False)
    obs = [env.reset()]

    def pol(k):
        out = env.step(model.predict(obs[0], deterministic=True)[0])
        obs[0] = out[0]
        return out
    P1, Q1 = _roll(env, pol)
    base = json.loads((ROOT / "results" / "race" / "baseline.json").read_text())["cascaded_pd"]["best"]
    f, _ = spline_through_gates(2, base["seg_time"])
    env2 = RaceVecEnv(1, laps=2, seed=5, auto_reset=False, random_start=False)
    env2.reset()
    p0, v0, _ = f(0.0)
    env2.quad.p[:] = p0
    env2.quad.v[:] = v0
    ctl = Cascaded(1)

    def bl(k):
        p, v, a = f(k * NOM.dt)
        u = ctl(env2.quad, p[None], v[None], a[None])
        return env2.advance(np.clip(u, 0, NOM.umax), env2.last_a)
    P2, Q2 = _roll(env2, bl)
    ref = f(np.arange(0, 7 * base["seg_time"], 0.02))[0]
    gates = [(g[:3], g[3]) for g in TRACK]
    return [(f"PPO racer ({len(P1) * NOM.dt / 2:.2f} s/lap)", P1, Q1),
            (f"spline + cascaded PD ({len(P2) * NOM.dt / 2:.2f} s/lap)", P2, Q2)], ref, gates
