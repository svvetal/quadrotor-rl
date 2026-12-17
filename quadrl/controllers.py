"""Batched classical baselines, ported from course_sim/quadrotor.py.

* ``Cascaded``: geometric cascaded PD (Part B-2), gains from the course spiral tuning.
* ``CascadedPI``: PD + integral disturbance estimate (Part B-3, K_I = 2.8).
* ``L1Adaptive``: cascaded PD + L1 adaptive augmentation on the translational dynamics
  (piecewise-constant adaptation law + low-pass filter), the B-3 bonus method.

All controllers use the *nominal* model (mass, inertia, mixer); they never see randomised
parameters. Each returns rotor thrust commands (N,4) in newtons.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .dynamics import G, NOM, NOM_B_INV
from .rotations import vee

E3 = np.array([0.0, 0.0, 1.0])
J_NOM = np.array(NOM.J)


@dataclasses.dataclass
class Gains:
    kp: float = 8.0
    kd: float = 4.5
    kp_att: float = 150.0
    kd_att: float = 18.0


def attitude_from_force(f_d: np.ndarray, yaw_d: np.ndarray) -> np.ndarray:
    n = f_d.shape[0]
    fn = np.linalg.norm(f_d, axis=1, keepdims=True)
    z_d = np.where(fn > 1e-8, f_d / np.maximum(fn, 1e-8), E3)
    x_h = np.stack([np.cos(yaw_d), np.sin(yaw_d), np.zeros(n)], -1)
    y_d = np.cross(z_d, x_h)
    yn = np.linalg.norm(y_d, axis=1, keepdims=True)
    bad = yn[:, 0] < 1e-8
    if bad.any():
        y_d[bad] = np.cross(z_d[bad], np.array([0.0, 1.0, 0.0]))
        yn[bad] = np.linalg.norm(y_d[bad], axis=1, keepdims=True)
    y_d = y_d / yn
    x_d = np.cross(y_d, z_d)
    return np.stack([x_d, y_d, z_d], axis=-1)  # columns


def geometric_inner(f_d, yaw_d, R, omega, g: Gains):
    """Course B-2 steps 2-5: desired attitude, thrust, attitude PD, mixer."""
    R_d = attitude_from_force(f_d, yaw_d)
    T = NOM.m * np.einsum("ni,ni->n", f_d, R[:, :, 2])
    R_e = np.einsum("nji,njk->nik", R_d, R)
    e_R = 0.5 * vee(R_e - np.transpose(R_e, (0, 2, 1)))
    alpha = -g.kp_att * e_R - g.kd_att * omega
    tau = J_NOM * alpha + np.cross(omega, J_NOM * omega)
    tt = np.concatenate([T[:, None], tau], axis=1)
    return tt @ NOM_B_INV.T


class Cascaded:
    name = "cascaded_pd"

    def __init__(self, n: int, gains: Gains | None = None):
        self.n, self.g = n, gains or Gains()

    def reset(self, idx=slice(None)):
        pass

    def outer(self, p, v, p_d, v_d, a_d):
        return np.array([0, 0, G]) - self.g.kp * (p - p_d) - self.g.kd * (v - v_d) + a_d

    def __call__(self, quad, p_d, v_d, a_d, yaw_d=None):
        yaw_d = np.zeros(self.n) if yaw_d is None else yaw_d
        f_d = self.outer(quad.p, quad.v, p_d, v_d, a_d)
        return geometric_inner(f_d, yaw_d, quad.R, quad.omega, self.g)


class CascadedPI(Cascaded):
    name = "cascaded_pid"

    def __init__(self, n: int, gains: Gains | None = None, ki: float = 2.8, dt: float = NOM.dt):
        super().__init__(n, gains)
        self.ki, self.dt = ki, dt
        self.d_hat = np.zeros((n, 3))

    def reset(self, idx=slice(None)):
        self.d_hat[idx] = 0.0

    def outer(self, p, v, p_d, v_d, a_d):
        e_p = p - p_d
        self.d_hat += self.ki * e_p * self.dt
        return super().outer(p, v, p_d, v_d, a_d) - self.d_hat


class L1Adaptive(Cascaded):
    """L1 adaptive augmentation of the outer loop.

    State predictor on velocity:  v_hat' = g + T R e3 / m_nom + sigma_hat + A_s (v_hat - v)
    Piecewise-constant adaptation: sigma_hat = -Phi^-1 exp(A_s dt) (v_hat - v),  Phi = A_s^-1 (exp(A_s dt) - I)
    Control: f_d = cascaded PD - LPF(sigma_hat).
    sigma_hat lumps every matched/unmatched translational uncertainty: wind, mass error, thrust loss.
    """
    name = "l1_adaptive"

    def __init__(self, n: int, gains: Gains | None = None, a_s: float = 10.0, cutoff_hz: float = 4.0,
                 dt: float = NOM.dt):
        super().__init__(n, gains)
        self.dt, self.a_s = dt, a_s
        e = np.exp(-a_s * dt)
        phi = (1 - e) / a_s
        self.gain = e / phi
        self.lpf = 1 - np.exp(-2 * np.pi * cutoff_hz * dt)
        self.v_hat = np.zeros((n, 3))
        self.sigma = np.zeros((n, 3))
        self.sigma_f = np.zeros((n, 3))
        self.last_T = np.full(n, NOM.m * G)
        self.started = np.zeros(n, dtype=bool)

    def reset(self, idx=slice(None)):
        self.sigma[idx] = self.sigma_f[idx] = 0.0
        self.last_T[idx] = NOM.m * G
        self.started[idx] = False

    def __call__(self, quad, p_d, v_d, a_d, yaw_d=None):
        v = quad.v
        new = ~self.started
        self.v_hat[new] = v[new]
        self.started[:] = True
        err = self.v_hat - v
        self.sigma = -self.gain * err
        self.sigma_f += self.lpf * (self.sigma - self.sigma_f)
        yaw_d = np.zeros(self.n) if yaw_d is None else yaw_d
        f_d = super().outer(quad.p, v, p_d, v_d, a_d) - self.sigma_f
        u = geometric_inner(f_d, yaw_d, quad.R, quad.omega, self.g)
        u_c = np.clip(u, 0.0, NOM.umax)
        T = u_c.sum(1)
        # propagate the predictor one step with the commanded (nominal-model) thrust
        acc = np.array([0, 0, -G]) + (T / NOM.m)[:, None] * quad.R[:, :, 2] + self.sigma - self.a_s * err
        self.v_hat = self.v_hat + self.dt * acc
        return u


BASELINES = {"cascaded_pd": Cascaded, "cascaded_pid": CascadedPI, "l1_adaptive": L1Adaptive}
