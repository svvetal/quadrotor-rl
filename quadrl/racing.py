"""Stage 5: time-optimal gate racing (after Song et al., "Reaching the limit in autonomous racing",
Science Robotics 2023), on the same Crazyflie-scale dynamics.

Policy: PPO, collective thrust + body rates (ctbr) or rotor thrusts (srt).
Reward:  r_t = (d_{t-1} - d_t) * w_prog  - w_rate * ||omega||  + gate bonus,  crash -> -penalty
where d is the distance to the centre of the next gate. A gate is passed when the drone crosses
its plane within the gate radius; crossing outside the radius, flying more than 3 m off the track
or flipping ends the episode as a crash.

Baseline: a minimum-snap-style polynomial (C2 cubic-spline in time) through the gate centres,
time-scaled until the cascaded PD controller can just still fly it.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from .dynamics import NOM, NOM_B_INV, BatchQuad, Params
from .rotations import random_tilt_quat

# A 3D figure-8-like track with 7 gates (centre xyz, yaw of the gate normal in rad), ~16 m per lap
TRACK = np.array([
    [2.0, 0.0, 1.0, np.pi / 2],
    [2.5, 2.5, 1.5, np.pi],
    [0.0, 3.0, 1.0, np.pi],
    [-2.5, 2.5, 0.6, -np.pi / 2],
    [-2.0, 0.0, 1.2, -np.pi / 2],
    [-2.5, -2.5, 1.6, 0.0],
    [0.0, -2.0, 1.0, np.pi / 4],
])
# gate normals follow the chord from the previous to the next gate
_d = np.roll(TRACK[:, :3], -1, 0) - np.roll(TRACK[:, :3], 1, 0)
TRACK[:, 3] = np.arctan2(_d[:, 1], _d[:, 0])
GATE_RADIUS = 0.5
CTBR_RATE, CTBR_KP = 10.0, 20.0


def gate_normals(track=TRACK):
    yaw = track[:, 3]
    return np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], 1)


class RaceVecEnv(VecEnv):
    def __init__(self, n: int, action: str = "ctbr", laps: int = 2, seed: int = 0, dr: bool = False,
                 w_prog: float = 1.0, w_rate: float = 0.002, gate_bonus: float = 5.0, crash_penalty: float = 5.0,
                 auto_reset: bool = True, random_start: bool = True):
        self.action, self.laps, self.dr = action, laps, dr
        self.w_prog, self.w_rate, self.gate_bonus, self.crash_penalty = w_prog, w_rate, gate_bonus, crash_penalty
        self.auto_reset, self.random_start = auto_reset, random_start
        self.rng = np.random.default_rng(seed)
        self.quad = BatchQuad(n, seed=seed + 1)
        self.G = TRACK[:, :3]
        self.Nrm = gate_normals()
        self.ng = len(TRACK)
        self.target = np.zeros(n, dtype=int)   # index of next gate (mod ng)
        self.passed = np.zeros(n, dtype=int)   # gates passed this episode
        self.steps = np.zeros(n, dtype=int)
        self.max_steps = int(30.0 / NOM.dt)
        self.last_a = np.zeros((n, 4))
        self.prev_d = np.zeros(n)
        self.ep_ret = np.zeros(n)
        hover = 2 * NOM.hover_u / NOM.umax - 1
        self.hover_a = np.array([hover, 0, 0, 0]) if action == "ctbr" else np.full(4, hover)
        super().__init__(n, gym.spaces.Box(-np.inf, np.inf, (3 + 3 + 9 + 3 + 6 + 6 + 4,), np.float32),
                         gym.spaces.Box(-1, 1, (4,), np.float32))

    # ------------------------------------------------------------------
    def _reset_rows(self, idx):
        k = len(idx)
        if k == 0:
            return
        start = self.rng.integers(0, self.ng, k) if self.random_start else np.zeros(k, dtype=int)
        prev = (start - 1) % self.ng
        # start between the previous gate and the target gate, near the previous gate
        frac = self.rng.uniform(0.1, 0.5, (k, 1)) if self.random_start else np.full((k, 1), 0.0)
        p = self.G[prev] + frac * (self.G[start] - self.G[prev])
        if self.random_start:
            p = p + self.rng.normal(0, 0.1, (k, 3))
            q = random_tilt_quat(self.rng, k, np.radians(10))
            v = self.rng.normal(0, 0.3, (k, 3))
        else:
            q, v = np.tile([1.0, 0, 0, 0], (k, 1)), np.zeros((k, 3))
        P = Params.nominal(k)
        if self.dr:
            P.m *= self.rng.uniform(0.9, 1.1, k)
            P.motor_gain[:] = self.rng.uniform(0.9, 1.0, (k, 4))
            P.delay[:] = self.rng.integers(0, 2, k)
        self.quad.reset_rows(idx, p, v, q, np.zeros((k, 3)), P)
        self.target[idx] = start
        self.passed[idx] = 0
        self.steps[idx] = 0
        self.last_a[idx] = self.hover_a
        self.prev_d[idx] = np.linalg.norm(self.G[start] - p, axis=1)
        self.ep_ret[idx] = 0.0

    def reset(self):
        self._reset_rows(np.arange(self.num_envs))
        return self._obs()

    def _obs(self):
        q = self.quad
        g1 = self.G[self.target]
        g2 = self.G[(self.target + 1) % self.ng]
        n1 = self.Nrm[self.target]
        n2 = self.Nrm[(self.target + 1) % self.ng]
        o = np.concatenate([np.clip(g1 - q.p, -5, 5) / 2, q.v / 5, q.R.reshape(-1, 9), q.omega / 10,
                            np.concatenate([np.clip(g2 - q.p, -6, 6) / 3, n1], 1),
                            np.concatenate([n2, np.full((self.num_envs, 3), 0.0)], 1), self.last_a], 1)
        return o.astype(np.float32)

    def _thrust(self, a):
        if self.action == "srt":
            return (a + 1) / 2 * NOM.umax
        q = self.quad
        T = (a[:, 0] + 1) / 2 * 4 * NOM.umax
        w_des = a[:, 1:] * np.array([CTBR_RATE, CTBR_RATE, CTBR_RATE / 3])
        J = np.array(NOM.J)
        tau = J * CTBR_KP * (w_des - q.omega) + np.cross(q.omega, J * q.omega)
        return np.concatenate([T[:, None], tau], 1) @ NOM_B_INV.T

    def step_async(self, actions):
        self._a = np.clip(np.asarray(actions, dtype=np.float64), -1, 1)

    def step_wait(self):
        return self.advance(self._thrust(self._a), self._a)

    def advance(self, u, a):
        q = self.quad
        p_old = q.p.copy()
        q.step(u)
        self.steps += 1
        g = self.G[self.target]
        nrm = self.Nrm[self.target]
        s_old = np.einsum("ni,ni->n", p_old - g, nrm)
        s_new = np.einsum("ni,ni->n", q.p - g, nrm)
        crossed = (s_old < 0) & (s_new >= 0)
        # crossing point
        lam = np.where(crossed, s_old / np.where(crossed, s_old - s_new, 1.0), 0.0)
        xp = p_old + lam[:, None] * (q.p - p_old)
        inside = np.linalg.norm(xp - g, axis=1) < GATE_RADIUS
        through = crossed & inside
        missed = crossed & ~inside
        d = np.linalg.norm(g - q.p, axis=1)
        r = self.w_prog * (self.prev_d - d) - self.w_rate * np.linalg.norm(q.omega, axis=1)
        r = r + self.gate_bonus * through
        self.passed += through
        self.target = np.where(through, (self.target + 1) % self.ng, self.target)
        g_new = self.G[self.target]
        self.prev_d = np.where(through, np.linalg.norm(g_new - q.p, axis=1), d)
        far = np.min(np.linalg.norm(q.p[:, None, :] - self.G[None], axis=2), axis=1) > 3.0
        crash = missed | far | (q.R[:, 2, 2] < 0) | (np.linalg.norm(q.omega, axis=1) > 35) | (q.p[:, 2] < 0)
        r = np.where(crash, r - self.crash_penalty, r)
        finished = self.passed >= self.laps * self.ng
        trunc = (self.steps >= self.max_steps) & ~crash & ~finished
        done = crash | finished | trunc
        self.last_a = a
        self.ep_ret += r
        obs = self._obs()
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            infos[i]["terminal_observation"] = obs[i].copy()
            infos[i]["TimeLimit.truncated"] = bool(trunc[i])
            infos[i]["episode"] = {"r": float(self.ep_ret[i]), "l": int(self.steps[i]), "crash": bool(crash[i]),
                                   "gates": int(self.passed[i]), "finished": bool(finished[i]),
                                   "time": float(self.steps[i] * NOM.dt)}
        if self.auto_reset and done.any():
            idx = np.flatnonzero(done)
            self._reset_rows(idx)
            obs[idx] = self._obs()[idx]
        return obs, r.astype(np.float32), done, infos

    # VecEnv boilerplate
    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [getattr(self, name)] * self.num_envs

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kw):
        return [getattr(self, name)(*args, **kw)] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [seed] * self.num_envs


# ---------------------------------------------------------------- classical baseline

def spline_through_gates(laps: int, seg_time: float):
    """Periodic C2 cubic spline through the gate centres, one segment per gate, constant segment time.
    Returns f(t) -> (p, v, a) for t in [0, laps * ng * seg_time]."""
    from scipy.interpolate import CubicSpline
    pts = np.vstack([TRACK[-1:, :3], np.tile(TRACK[:, :3], (laps, 1)), TRACK[:1, :3]])
    # close the loop: periodic spline on one lap, then evaluate modulo the lap time
    lap = np.vstack([TRACK[-1:, :3], TRACK[:, :3]])
    t = np.arange(len(lap)) * seg_time
    cs = CubicSpline(t, lap, bc_type="periodic")
    T_lap = t[-1]

    def f(tt):
        tt = np.asarray(tt) % T_lap
        return cs(tt), cs(tt, 1), cs(tt, 2)
    del pts
    return f, T_lap
