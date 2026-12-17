"""Fixed evaluation suite shared by the classical baselines and the learned policies.

A scenario = a set of reference trajectories x a physical condition. Every scenario is run with
the same seeds for every controller. Metrics: position RMSE over the whole run (m), crash rate,
and the RMSE over the last 70% of the run (after the initial transient).
"""

from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np

from . import trajectories as trj
from .dynamics import NOM, Params, WindConfig
from .env import DR_RANGES, DR_WIND, EnvConfig, QuadVecEnv, sample_params

COURSE_T = 3 * np.pi  # the course scripts run for 3*pi seconds


def _rep(tb: trj.TrajBatch, k: int) -> trj.TrajBatch:
    out = trj.TrajBatch(tb.n * k)
    for f in ("c", "l", "A", "w", "phi", "kind"):
        setattr(out, f, np.repeat(getattr(tb, f), k, axis=0))
    return out


TASKS = {
    "setpoint": lambda: _rep(trj.course_setpoint(), 10),
    "helix": lambda: _rep(trj.course_helix(), 10),
    "figure8": lambda: _rep(trj.figure8(), 10),
    "fast_figure8": lambda: _rep(trj.fast_figure8(), 10),
    "random": lambda: trj.random_eval(20),
}


@dataclasses.dataclass
class Condition:
    name: str
    wind: WindConfig = dataclasses.field(default_factory=WindConfig)
    params: Callable[[int, np.random.Generator], Params] | None = None


def _payload(scale):
    def f(n, rng):
        P = Params.nominal(n)
        P.m *= scale
        return P
    return f


def _weak_motor(gain):
    def f(n, rng):
        P = Params.nominal(n)
        P.motor_gain[np.arange(n), rng.integers(0, 4, n)] = gain
        return P
    return f


def _delay_lag(delay, tau):
    def f(n, rng):
        P = Params.nominal(n)
        P.delay[:] = delay
        P.tau_motor[:] = tau
        return P
    return f


def _dr(n, rng):
    return sample_params(rng, n, DR_RANGES, True)


CONDITIONS = {
    "nominal": Condition("nominal"),
    "course_const_wind": Condition("course_const_wind", WindConfig(kind="course_const")),
    "course_tv_wind": Condition("course_tv_wind", WindConfig(kind="course_tv")),
    "dr_random": Condition("dr_random", DR_WIND, _dr),
    # Stage 4 stress conditions (outside the training ranges)
    "payload_1.4x": Condition("payload_1.4x", params=_payload(1.4)),
    "weak_motor_0.7": Condition("weak_motor_0.7", params=_weak_motor(0.7)),
    "delay_30ms_lag_40ms": Condition("delay_30ms_lag_40ms", params=_delay_lag(3, 0.04)),
    "strong_wind": Condition("strong_wind", WindConfig(kind="random", const_max=2.0, sin_amp_max=1.5,
                                                         gust_std=0.6, drag_max=0.5)),
}


def make_eval_env(task: str, cond: str, obs: str = "base", hist_len: int = 20, seed: int = 0,
                  episode_s: float = COURSE_T, action: str = "srt") -> QuadVecEnv:
    tb = TASKS[task]()
    c = CONDITIONS[cond]
    rng = np.random.default_rng(seed + 100)
    params = c.params(tb.n, rng) if c.params else Params.nominal(tb.n)
    cfg = EnvConfig(episode_s=episode_s, obs=obs, hist_len=hist_len, wind=c.wind, fixed_traj=tb,
                    fixed_params=params, exact_start=True, auto_reset=False, action=action)
    env = QuadVecEnv(tb.n, cfg, seed=seed)
    return env


def run(env: QuadVecEnv, act: Callable, controller=None, record: bool = False) -> dict:
    """``act(obs) -> actions in [-1,1]`` for a policy, or pass ``controller`` (classical, thrust output)."""
    obs = env.reset()
    if controller is not None:
        controller.reset()
    n, T = env.num_envs, env.max_steps
    alive = np.ones(n, dtype=bool)
    sq = np.zeros(n)
    sq_late = np.zeros(n)
    cnt = np.zeros(n)
    cnt_late = np.zeros(n)
    late0 = int(0.3 * T)
    traj = {"p": [], "p_d": [], "q": []} if record else None
    for k in range(T):
        if controller is not None:
            p_d, v_d, a_d = env.traj.eval(env.t)
            obs, _, done, infos = env.step_thrust(controller(env.quad, p_d, v_d, a_d))
        else:
            obs, _, done, infos = env.step(act(obs))
        p_d, _, _ = env.traj.eval(env.t)
        e2 = np.sum((env.quad.p - p_d) ** 2, axis=1)
        crashed_now = done & np.array([bool(i.get("episode", {}).get("crash", False)) for i in infos])
        alive &= ~crashed_now
        e2 = np.where(np.isfinite(e2), e2, 0.0)
        sq += np.where(alive, e2, 0)
        cnt += alive
        if k >= late0:
            sq_late += np.where(alive, e2, 0)
            cnt_late += alive
        if record:
            traj["p"].append(env.quad.p.copy())
            traj["p_d"].append(p_d.copy())
            traj["q"].append(env.quad.q.copy())
        if not alive.any():
            break
    ok = alive
    res = {
        "crash_rate": float(1 - ok.mean()),
        "rmse": float(np.sqrt(sq.sum() / max(cnt.sum(), 1))),
        "rmse_late": float(np.sqrt(sq_late[ok].sum() / max(cnt_late[ok].sum(), 1))) if ok.any() else float("nan"),
        "n": int(n),
    }
    if record:
        res["traj"] = {k: np.stack(v, 1) for k, v in traj.items()}
    return res


def sb3_actor(model, deterministic: bool = True):
    def act(obs):
        a, _ = model.predict(obs, deterministic=deterministic)
        return a
    return act


__all__ = ["TASKS", "CONDITIONS", "make_eval_env", "run", "sb3_actor", "NOM"]
