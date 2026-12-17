"""Vectorised RL environment: N quadrotors tracking references, as a Stable-Baselines3 VecEnv.

The policy outputs the four rotor thrusts directly (end-to-end, no classical controller
underneath): action a in [-1, 1]^4 maps to u = (a + 1) / 2 * umax. Control runs at 100 Hz like the
course sim.

Observation blocks (``obs`` config):
  base  e_p, e_v, R (9), omega, 3 look-ahead reference offsets, a_d, last action      -> 34
  priv  base + true normalised parameters (11) + true disturbance (3)                  -> 48 (teacher)
  hist  base + last H steps of [v, R, omega, action] (19 H)                            (RMA student)
  l1    base + L1 disturbance estimate sigma_hat (3)                                   (DATT-style)
"""

from __future__ import annotations

import dataclasses

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from . import trajectories as trj
from .dynamics import G, NOM, NOM_B_INV, BatchQuad, Params, Wind, WindConfig
from .rotations import random_tilt_quat

LOOKAHEAD = (0.1, 0.2, 0.4)  # seconds
CTBR_RATE = 10.0  # rad/s at |a| = 1
CTBR_KP = 20.0    # rate-loop gain (1/s)

# Stage 2 domain-randomisation ranges (multipliers on nominal unless noted)
DR_RANGES = dict(
    mass=(0.85, 1.25), inertia=(0.8, 1.25), arm=(0.95, 1.05), t2t=(0.8, 1.2), motor_gain=(0.85, 1.0),
    tau_motor=(0.0, 0.03), delay=(0, 2), noise=(0.5, 1.5),
)
DR_WIND = WindConfig(kind="random", const_max=1.0, sin_amp_max=1.0, gust_std=0.3, drag_max=0.3)


@dataclasses.dataclass
class EnvConfig:
    episode_s: float = 5.0
    obs: str = "base"            # base | priv | hist | l1
    action: str = "srt"          # srt = 4 rotor thrusts | ctbr = collective thrust + body rates
    hist_len: int = 20
    dr: bool = False
    dr_ranges: dict = dataclasses.field(default_factory=lambda: dict(DR_RANGES))
    wind: WindConfig = dataclasses.field(default_factory=WindConfig)
    noise: bool = True
    traj_mix: tuple = (0.2, 0.3, 0.2, 0.3)
    a_max: float = 6.0
    init_pos: float = 0.3
    init_vel: float = 0.3
    init_tilt_deg: float = 20.0
    init_omega: float = 1.0
    rest_start_frac: float = 0.3   # share of episodes that start level, at rest, on p_d(0) (like the course runs)
    # reward weights
    w_pos: float = 2.0
    w_vel: float = 0.2
    w_omega: float = 0.05
    w_tilt: float = 0.5
    w_dact: float = 0.1
    alive: float = 1.0
    crash_penalty: float = 20.0
    crash_dist: float = 2.0
    # evaluation hooks
    fixed_traj: trj.TrajBatch | None = None   # one row per env
    fixed_params: Params | None = None
    exact_start: bool = False                 # start at p_d(0), v = 0, level, like the course scripts
    auto_reset: bool = True


def obs_dim(cfg: EnvConfig) -> int:
    return obs_dim_mode(cfg.obs, cfg.hist_len)


BASE_DIM, PRIV_DIM = 34, 14


def obs_dim_mode(mode: str, hist_len: int) -> int:
    return BASE_DIM + {"base": 0, "priv": PRIV_DIM, "hist": 19 * hist_len, "l1": 3,
                       "hist_priv": PRIV_DIM + 19 * hist_len}[mode]


def sample_params(rng, k: int, ranges: dict, noise: bool) -> Params:
    P = Params.nominal(k, noise)
    u = lambda key, size=None: rng.uniform(*ranges[key], size=size if size else k)  # noqa: E731
    P.m *= u("mass")
    P.J *= u("inertia", (k, 3))
    P.arm *= u("arm")
    P.t2t *= u("t2t")
    P.motor_gain[:] = u("motor_gain", (k, 4))
    P.tau_motor[:] = u("tau_motor")
    P.delay[:] = rng.integers(ranges["delay"][0], ranges["delay"][1] + 1, k)
    ns = u("noise")
    P.sigma_t *= ns
    P.sigma_r *= ns
    return P


class L1Estimator:
    """Policy-agnostic L1 disturbance estimate from commanded thrust (input for the DATT-style policy)."""

    def __init__(self, n, a_s=10.0, cutoff_hz=4.0, dt=NOM.dt):
        e = np.exp(-a_s * dt)
        self.gain, self.a_s, self.dt = e / ((1 - e) / a_s), a_s, dt
        self.lpf = 1 - np.exp(-2 * np.pi * cutoff_hz * dt)
        self.v_hat = np.zeros((n, 3))
        self.sigma_f = np.zeros((n, 3))
        self.sigma = np.zeros((n, 3))

    def reset(self, idx, v):
        self.v_hat[idx] = v
        self.sigma_f[idx] = self.sigma[idx] = 0.0

    def update(self, v, R, u_cmd):
        err = self.v_hat - v
        self.sigma = -self.gain * err
        self.sigma_f += self.lpf * (self.sigma - self.sigma_f)
        T = np.clip(u_cmd, 0, NOM.umax).sum(1)
        acc = np.array([0, 0, -G]) + (T / NOM.m)[:, None] * R[:, :, 2] + self.sigma - self.a_s * err
        self.v_hat = self.v_hat + self.dt * acc


class QuadVecEnv(VecEnv):
    def __init__(self, n: int, cfg: EnvConfig | None = None, seed: int = 0):
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(seed)
        self.quad = BatchQuad(n, seed=seed + 7919, noise=self.cfg.noise)
        self.wind = Wind(n, self.cfg.wind, self.rng)
        self.traj = trj.TrajBatch(n)
        self.t = np.zeros(n)
        self.steps = np.zeros(n, dtype=int)
        self.max_steps = int(round(self.cfg.episode_s / NOM.dt))
        self.last_a = np.zeros((n, 4))
        self.l1 = L1Estimator(n)
        H = self.cfg.hist_len
        self.hist = np.zeros((n, H, 19))
        d = obs_dim(self.cfg)
        obs_space = gym.spaces.Box(-np.inf, np.inf, (d,), np.float32)
        act_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        super().__init__(n, obs_space, act_space)
        self._actions = None
        hover = 2 * NOM.hover_u / NOM.umax - 1.0
        self.hover_a = np.array([hover] * 4) if self.cfg.action == "srt" else np.array([hover, 0, 0, 0])
        self.ep_ret = np.zeros(n)
        self.ep_err = np.zeros(n)
        self.frozen = np.zeros(n, dtype=bool)  # crashed rows when auto_reset is off: state is held still

    # ------------------------------------------------------------------ resets
    def _reset_rows(self, idx: np.ndarray) -> None:
        k = len(idx)
        if k == 0:
            return
        c = self.cfg
        if c.fixed_traj is not None:
            self.traj.set_rows(idx, _take(c.fixed_traj, idx))
        else:
            self.traj.set_rows(idx, trj.sample(self.rng, k, c.traj_mix, c.a_max))
        if c.fixed_params is not None:
            P = _take_params(c.fixed_params, idx)
        elif c.dr:
            P = sample_params(self.rng, k, c.dr_ranges, c.noise)
        else:
            P = Params.nominal(k, c.noise)
        self.wind.reset_rows(idx)
        if c.fixed_params is None:
            P.c_drag[:] = self.wind.sample_drag(k)
        self.t[idx] = 0.0
        self.steps[idx] = 0
        p_d, v_d, _ = self.traj.eval(self.t[idx], idx)
        if c.exact_start:
            p, v = p_d * 0 + p_d, np.zeros((k, 3))
            q = np.tile([1.0, 0, 0, 0], (k, 1))
            om = np.zeros((k, 3))
        else:
            off = self.rng.normal(size=(k, 3))
            off *= (self.rng.uniform(0, c.init_pos, (k, 1)) / (np.linalg.norm(off, axis=1, keepdims=True) + 1e-9))
            p = p_d + off
            v = v_d * self.rng.uniform(0, 1, (k, 1)) + self.rng.uniform(-c.init_vel, c.init_vel, (k, 3))
            q = random_tilt_quat(self.rng, k, np.radians(c.init_tilt_deg))
            om = self.rng.uniform(-c.init_omega, c.init_omega, (k, 3))
            rest = self.rng.random(k) < c.rest_start_frac
            p[rest], v[rest], om[rest] = p_d[rest], 0.0, 0.0
            q[rest] = [1.0, 0, 0, 0]
        self.quad.reset_rows(idx, p, v, q, om, P)
        self.quad.v_wind[idx] = self.wind.v_wind[idx]
        self.last_a[idx] = self.hover_a
        self.l1.reset(idx, v)
        frame = self._hist_frame()[idx]
        self.hist[idx] = frame[:, None, :]
        self.ep_ret[idx] = 0.0
        self.ep_err[idx] = 0.0
        self.frozen[idx] = False

    def reset(self):
        self._reset_rows(np.arange(self.num_envs))
        return self._obs()

    # ------------------------------------------------------------------ observation
    def _hist_frame(self):
        q = self.quad
        return np.concatenate([q.v / 2.0, q.R.reshape(-1, 9), q.omega / 10.0, self.last_a], axis=1)

    def _obs(self, mode: str | None = None) -> np.ndarray:
        q, c = self.quad, self.cfg
        mode = mode or c.obs
        p_d, v_d, a_d = self.traj.eval(self.t)
        look = [self.traj.eval(self.t + h)[0] - q.p for h in LOOKAHEAD]
        parts = [np.clip(q.p - p_d, -2, 2), np.clip((q.v - v_d) / 2.0, -3, 3), q.R.reshape(-1, 9),
                 np.clip(q.omega / 10.0, -5, 5), *[np.clip(x, -3, 3) for x in look], a_d / 10.0, self.last_a]
        if mode in ("priv", "hist_priv"):
            parts += [q.params.privileged(), (q.d - q.params.c_drag[:, None] * (q.v - q.v_wind)) / 2.0]
        if mode in ("hist", "hist_priv"):
            parts += [self.hist.reshape(self.num_envs, -1)]
        elif mode == "l1":
            parts += [self.l1.sigma_f / 2.0]
        o = np.concatenate(parts, axis=1)
        return np.nan_to_num(o, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)

    # ------------------------------------------------------------------ stepping
    def action_to_thrust(self, a: np.ndarray) -> np.ndarray:
        return (np.clip(a, -1, 1) + 1.0) / 2.0 * NOM.umax

    def thrust_to_action(self, u: np.ndarray) -> np.ndarray:
        return np.clip(2 * u / NOM.umax - 1.0, -1, 1)

    def step_async(self, actions):
        self._actions = np.asarray(actions, dtype=np.float64)

    def step_wait(self):
        a = np.clip(self._actions, -1, 1)
        if self.cfg.action == "ctbr":
            return self._advance(self.ctbr_to_thrust(a), a)
        return self._advance(self.action_to_thrust(a), a)

    def ctbr_to_thrust(self, a: np.ndarray) -> np.ndarray:
        """Collective thrust + body-rate command -> rotor thrusts through a P rate loop (nominal model).

        a0 in [-1,1] -> T in [0, 4 umax]; a1..a3 -> body rates up to CTBR_RATE rad/s (yaw: a third of that).
        The rate loop is the inner loop of the course's cascaded controller (gain = its K_Dtau)."""
        q = self.quad
        T = (a[:, 0] + 1.0) / 2.0 * 4 * NOM.umax
        w_des = a[:, 1:] * np.array([CTBR_RATE, CTBR_RATE, CTBR_RATE / 3])
        J = np.array(NOM.J)
        tau = J * CTBR_KP * (w_des - q.omega) + np.cross(q.omega, J * q.omega)
        return np.concatenate([T[:, None], tau], axis=1) @ NOM_B_INV.T

    def step_thrust(self, u: np.ndarray):
        """Step with rotor thrusts from a classical controller (same physics/reward)."""
        a = self.thrust_to_action(u) if self.cfg.action == "srt" else self.last_a
        return self._advance(np.clip(u, 0, NOM.umax), a)

    def _advance(self, u, a):
        c, q = self.cfg, self.quad
        q.d = self.wind(self.t, NOM.dt)
        self.l1.update(q.v, q.R, u)
        fz = np.flatnonzero(self.frozen)
        held = (q.p[fz].copy(), q.v[fz].copy(), q.q[fz].copy(), q.omega[fz].copy()) if len(fz) else None
        q.step(u)
        if held is not None:  # crashed drones (evaluation only) stay where they crashed instead of diverging
            q.p[fz], q.v[fz], q.q[fz], q.omega[fz] = held
            q.v[fz] = 0.0
            q.omega[fz] = 0.0
            from .rotations import qtoR
            q.R[fz] = qtoR(q.q[fz])
        self.t += NOM.dt
        self.steps += 1
        p_d, v_d, _ = self.traj.eval(self.t)
        e_p = np.linalg.norm(q.p - p_d, axis=1)
        e_v = np.linalg.norm(q.v - v_d, axis=1)
        dact = np.sum((a - self.last_a) ** 2, axis=1)
        r = (c.alive - c.w_pos * e_p - c.w_vel * e_v - c.w_omega * np.linalg.norm(q.omega, axis=1)
             - c.w_tilt * (1.0 - q.R[:, 2, 2]) - c.w_dact * dact)
        crashed = (e_p > c.crash_dist) | (q.R[:, 2, 2] < 0.0) | (np.linalg.norm(q.omega, axis=1) > 35.0) \
            | ~np.isfinite(e_p)
        r = np.where(crashed, r - c.crash_penalty, r)
        self.last_a = a
        self.hist = np.roll(self.hist, 1, axis=1)
        self.hist[:, 0] = self._hist_frame()
        self.ep_ret += r
        self.ep_err += e_p
        trunc = (self.steps >= self.max_steps) & ~crashed
        done = crashed | trunc
        obs = self._obs()
        infos = [{} for _ in range(self.num_envs)]
        idx = np.flatnonzero(done)
        for i in idx:
            infos[i]["terminal_observation"] = obs[i].copy()
            infos[i]["TimeLimit.truncated"] = bool(trunc[i])
            infos[i]["episode"] = {"r": float(self.ep_ret[i]), "l": int(self.steps[i]),
                                   "crash": bool(crashed[i]), "mean_err": float(self.ep_err[i] / self.steps[i])}
        if c.auto_reset and len(idx):
            self._reset_rows(idx)
            obs[idx] = self._obs()[idx]
        elif len(idx):
            self.frozen[idx] = True
        return obs, r.astype(np.float32), done, infos

    # ------------------------------------------------------------------ VecEnv boilerplate
    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * len(self._idx(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)] * len(self._idx(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._idx(indices))

    def seed(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def _idx(self, indices):
        if indices is None:
            return range(self.num_envs)
        return [indices] if isinstance(indices, int) else indices


def _take(tb: trj.TrajBatch, idx) -> trj.TrajBatch:
    out = trj.TrajBatch(len(idx))
    for k in ("c", "l", "A", "w", "phi", "kind"):
        setattr(out, k, getattr(tb, k)[idx].copy())
    return out


def _take_params(P: Params, idx) -> Params:
    return Params(**{f.name: getattr(P, f.name)[idx].copy() for f in dataclasses.fields(P)})
