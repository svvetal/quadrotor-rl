"""Batched version of the 16-665 3D quadrotor (course_sim/quadrotor.py ``Quadrotor.dynamics``).

N drones are stepped at once with numpy. With every parameter at its nominal value, no motor lag,
no delay and no wind, one step is the same explicit-Euler update as the course code (checked in
tests/test_dynamics.py against ``course_sim``).

Extra physics used for domain randomisation (all off at nominal):

* per-drone mass, inertia, arm length, thrust-to-torque ratio;
* per-rotor thrust gain ("motor efficiency"; 0.7 = a weak motor);
* first-order motor lag ``tau_motor`` and an integer command delay in control steps;
* a disturbance acceleration ``d`` (wind), added exactly like the course's ``robot.d``,
  plus an optional linear drag term ``-c_drag * (v - v_wind)``.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .rotations import qintegrate, qtoR

G = 9.81


@dataclasses.dataclass
class Nominal:
    m: float = 0.027
    J: tuple = (8.571710e-5, 8.655602e-5, 15.261652e-5)
    arm: float = 0.0325
    t2t: float = 0.006
    umax: float = 0.012 * G  # per rotor (N)
    dt: float = 0.01
    sigma_t: float = 0.25
    sigma_r: float = 0.25

    @property
    def hover_u(self) -> float:
        return self.m * G / 4.0


NOM = Nominal()


def mixer(arm: np.ndarray, t2t: np.ndarray) -> np.ndarray:
    """Per-drone actuation matrix B (N,4,4): [T, tau_x, tau_y, tau_z] = B @ u."""
    n = arm.shape[0]
    B = np.zeros((n, 4, 4))
    B[:, 0, :] = 1.0
    B[:, 1, :] = arm[:, None] * np.array([-1, -1, 1, 1])
    B[:, 2, :] = arm[:, None] * np.array([-1, 1, 1, -1])
    B[:, 3, :] = t2t[:, None] * np.array([-1, 1, -1, 1])
    return B


NOM_B = mixer(np.array([NOM.arm]), np.array([NOM.t2t]))[0]
NOM_B_INV = np.linalg.inv(NOM_B)


@dataclasses.dataclass
class Params:
    """Physical parameters, one row per drone."""
    m: np.ndarray          # (N,)
    J: np.ndarray          # (N,3) diagonal inertia
    arm: np.ndarray        # (N,)
    t2t: np.ndarray        # (N,)
    motor_gain: np.ndarray  # (N,4)
    tau_motor: np.ndarray  # (N,) seconds, 0 = instantaneous
    delay: np.ndarray      # (N,) int control steps
    c_drag: np.ndarray     # (N,) 1/s linear drag on air-relative velocity
    sigma_t: np.ndarray    # (N,)
    sigma_r: np.ndarray    # (N,)

    @staticmethod
    def nominal(n: int, noise: bool = True) -> "Params":
        s = 1.0 if noise else 0.0
        return Params(
            m=np.full(n, NOM.m), J=np.tile(np.array(NOM.J), (n, 1)), arm=np.full(n, NOM.arm),
            t2t=np.full(n, NOM.t2t), motor_gain=np.ones((n, 4)), tau_motor=np.zeros(n),
            delay=np.zeros(n, dtype=int), c_drag=np.zeros(n),
            sigma_t=np.full(n, NOM.sigma_t * s), sigma_r=np.full(n, NOM.sigma_r * s))

    def set_rows(self, idx: np.ndarray, other: "Params") -> None:
        for f in dataclasses.fields(self):
            getattr(self, f.name)[idx] = getattr(other, f.name)

    def privileged(self) -> np.ndarray:
        """Normalised parameter vector for a privileged teacher (N,11)."""
        return np.concatenate([
            (self.m / NOM.m - 1.0)[:, None] * 2.0,
            (self.J / np.array(NOM.J) - 1.0) * 2.0,
            (self.motor_gain - 1.0) * 3.0,
            (self.t2t / NOM.t2t - 1.0)[:, None],
            (self.tau_motor / 0.03)[:, None],
            (self.delay / 2.0)[:, None],
        ], axis=1)


class BatchQuad:
    """State and one-step dynamics for N quadrotors."""

    MAX_DELAY = 4

    def __init__(self, n: int, seed: int | None = None, noise: bool = True):
        self.n = n
        self.dt = NOM.dt
        self.rng = np.random.default_rng(seed)
        self.params = Params.nominal(n, noise)
        self.p = np.zeros((n, 3))
        self.v = np.zeros((n, 3))
        self.q = np.tile(np.array([1.0, 0, 0, 0]), (n, 1))
        self.R = np.tile(np.eye(3), (n, 1, 1))
        self.omega = np.zeros((n, 3))
        self.u_act = np.full((n, 4), NOM.hover_u)  # rotor thrusts actually produced (after lag)
        self.cmd_buf = np.full((n, self.MAX_DELAY + 1, 4), NOM.hover_u)
        self.d = np.zeros((n, 3))       # disturbance acceleration (set by the wind model)
        self.v_wind = np.zeros((n, 3))  # air velocity for the drag term
        self._refresh_mixer()

    def _refresh_mixer(self) -> None:
        self.B = mixer(self.params.arm, self.params.t2t)

    def reset_rows(self, idx, p, v, q, omega, params: Params | None = None) -> None:
        if params is not None:
            self.params.set_rows(idx, params)
            self._refresh_mixer()
        self.p[idx], self.v[idx], self.q[idx], self.omega[idx] = p, v, q, omega
        self.R[idx] = qtoR(self.q[idx])
        hover = (self.params.m[idx] * G / 4.0)[:, None]
        self.u_act[idx] = hover
        self.cmd_buf[idx] = hover[:, None, :]
        self.d[idx] = 0.0
        self.v_wind[idx] = 0.0

    def step(self, u_cmd: np.ndarray) -> None:
        """Advance all drones by dt given commanded rotor thrusts (N,4) in newtons."""
        P = self.params
        dt = self.dt
        u_cmd = np.clip(u_cmd, 0.0, NOM.umax)
        # command delay: shift the buffer, read the entry `delay` steps old
        self.cmd_buf = np.roll(self.cmd_buf, 1, axis=1)
        self.cmd_buf[:, 0] = u_cmd
        u_del = self.cmd_buf[np.arange(self.n), P.delay]
        # first-order motor lag (tau = 0 -> instantaneous)
        alpha = np.where(P.tau_motor > 0, dt / np.maximum(P.tau_motor, dt), 1.0)[:, None]
        self.u_act = self.u_act + alpha * (u_del - self.u_act)
        u = np.clip(self.u_act * P.motor_gain, 0.0, NOM.umax * P.motor_gain)

        tt = np.einsum("nij,nj->ni", self.B, u)
        T, tau = tt[:, 0], tt[:, 1:]
        z_b = self.R[:, :, 2]
        acc = np.array([0, 0, -G]) + (T / P.m)[:, None] * z_b
        acc = acc - P.c_drag[:, None] * (self.v - self.v_wind)
        Jw = P.J * self.omega
        omegadot = (tau - np.cross(self.omega, Jw)) / P.J

        nt = self.rng.standard_normal((self.n, 3)) * P.sigma_t[:, None]
        nr = self.rng.standard_normal((self.n, 3)) * P.sigma_r[:, None]
        self.p = self.p + dt * self.v
        self.v = self.v + dt * acc + dt * (nt + self.d)
        self.q = qintegrate(self.q, self.omega, dt)
        self.q /= np.linalg.norm(self.q, axis=1, keepdims=True)
        self.R = qtoR(self.q)
        self.omega = np.clip(self.omega + dt * omegadot + dt * nr, -200.0, 200.0)
        self.v = np.clip(self.v, -50.0, 50.0)


# ---------------------------------------------------------------- wind / disturbance models

@dataclasses.dataclass
class WindConfig:
    """Disturbance acceleration d(t) = const + sinusoid + gust (OU), all in m/s^2.

    ``kind``: "none", "course_const" ([0.5,0.5,1.0]), "course_tv" ([0.5, sin t, cos(sqrt2 t)]),
    or "random" (magnitudes drawn per episode up to the limits below).
    """
    kind: str = "none"
    const_max: float = 1.0
    sin_amp_max: float = 1.0
    sin_freq: tuple = (0.2, 1.5)  # rad/s range
    gust_std: float = 0.0
    gust_tau: float = 0.5
    drag_max: float = 0.0  # c_drag upper limit (1/s), with a random wind velocity up to 3 m/s


class Wind:
    def __init__(self, n: int, cfg: WindConfig, rng: np.random.Generator):
        self.n, self.cfg, self.rng = n, cfg, rng
        self.const = np.zeros((n, 3))
        self.amp = np.zeros((n, 3))
        self.freq = np.zeros((n, 3))
        self.phase = np.zeros((n, 3))
        self.gust = np.zeros((n, 3))
        self.v_wind = np.zeros((n, 3))

    def reset_rows(self, idx: np.ndarray) -> None:
        k = len(idx)
        c, r = self.cfg, self.rng
        self.const[idx] = self.amp[idx] = self.freq[idx] = self.phase[idx] = self.gust[idx] = 0.0
        self.v_wind[idx] = 0.0
        if c.kind == "course_const":
            self.const[idx] = [0.5, 0.5, 1.0]
        elif c.kind == "course_tv":
            self.const[idx] = [0.5, 0.0, 0.0]
            self.amp[idx] = [0.0, 1.0, 1.0]
            self.freq[idx] = [0.0, 1.0, np.sqrt(2.0)]
            self.phase[idx] = [0.0, 0.0, np.pi / 2]
        elif c.kind == "random":
            dirs = r.normal(size=(k, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            self.const[idx] = dirs * r.uniform(0, c.const_max, (k, 1))
            self.amp[idx] = r.uniform(0, c.sin_amp_max, (k, 3))
            self.freq[idx] = r.uniform(*c.sin_freq, (k, 3))
            self.phase[idx] = r.uniform(0, 2 * np.pi, (k, 3))
            vw = r.normal(size=(k, 3)) * np.array([1, 1, 0.2])
            vw /= np.linalg.norm(vw, axis=1, keepdims=True) + 1e-9
            self.v_wind[idx] = vw * r.uniform(0, 3.0, (k, 1))

    def sample_drag(self, k: int) -> np.ndarray:
        if self.cfg.kind == "random" and self.cfg.drag_max > 0:
            return self.rng.uniform(0, self.cfg.drag_max, k)
        return np.zeros(k)

    def __call__(self, t: np.ndarray, dt: float) -> np.ndarray:
        c = self.cfg
        if c.gust_std > 0 and c.kind == "random":
            a = dt / c.gust_tau
            self.gust += -a * self.gust + np.sqrt(2 * a) * c.gust_std * self.rng.standard_normal(self.gust.shape)
        return self.const + self.amp * np.sin(self.freq * t[:, None] + self.phase) + self.gust
