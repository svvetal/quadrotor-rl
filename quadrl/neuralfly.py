"""Neural-Fly-style learned adaptive controller (O'Connell et al., Science Robotics 2022), simplified.

Residual dynamics model:  y = v_dot - (g + T R e3 / m_nom)  ~=  Phi(x)^T a(wind)
* Phi(x): neural basis (h features + a constant) of x = [v, body z axis, T / m_nom], learned offline
  across many wind conditions by meta-learning: for each condition, a is the ridge-regression fit on
  part of the data, and Phi is trained so that this fit predicts the rest (DAIML without the
  adversarial term).
* Online, a is adapted by recursive least squares with forgetting (instead of the paper's composite
  adaptation law), and the cascaded PD controller cancels the predicted residual.

Differences from the paper are deliberate simplifications: no domain-adversarial loss, RLS instead of
composite adaptation, and the residual measured from finite-differenced velocity.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .controllers import Cascaded, Gains, geometric_inner
from .dynamics import G, NOM

X_DIM = 7


def features_np(v, R, T):
    return np.concatenate([v / 2.0, R[:, :, 2], (T / NOM.m / G)[:, None]], axis=1)


class Basis(nn.Module):
    def __init__(self, h: int = 6):
        super().__init__()
        self.h = h
        self.net = nn.Sequential(nn.Linear(X_DIM, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, h))

    def forward(self, x):
        phi = self.net(x)
        return torch.cat([phi, torch.ones_like(phi[..., :1])], dim=-1)  # constant feature last


class NeuralFly(Cascaded):
    name = "neural_fly"

    def __init__(self, n: int, basis: Basis, gains: Gains | None = None, forget: float = 0.99,
                 p0: float = 10.0, dt: float = NOM.dt):
        super().__init__(n, gains)
        self.basis, self.forget, self.p0, self.dt = basis.eval(), forget, p0, dt
        k = basis.h + 1
        self.k = k
        self.a = np.zeros((n, k, 3))
        self.P = np.tile(np.eye(k) * p0, (n, 1, 1))
        self.prev_v = None
        self.prev_phi = None
        self.prev_nom = None

    def reset(self, idx=slice(None)):
        self.a[idx] = 0.0
        self.P[idx] = np.eye(self.k) * self.p0
        self.prev_v = self.prev_phi = self.prev_nom = None

    @torch.no_grad()
    def _phi(self, v, R, T):
        x = torch.as_tensor(features_np(v, R, T), dtype=torch.float32)
        return self.basis(x).numpy()

    def __call__(self, quad, p_d, v_d, a_d, yaw_d=None):
        v, R = quad.v, quad.R
        # RLS update with the residual measured over the last step
        if self.prev_v is not None:
            y = (v - self.prev_v) / self.dt - self.prev_nom
            ph = self.prev_phi
            Pphi = np.einsum("nij,nj->ni", self.P, ph)
            denom = self.forget + np.einsum("ni,ni->n", ph, Pphi)
            K = Pphi / denom[:, None]
            err = y - np.einsum("ni,nij->nj", ph, self.a)
            self.a += K[:, :, None] * err[:, None, :]
            self.P = (self.P - K[:, :, None] * Pphi[:, None, :]) / self.forget
        # predicted residual at the current state (use the last thrust as the thrust feature)
        T_prev = np.full(self.n, NOM.m * G) if self.prev_nom is None else self._T_last
        phi = self._phi(v, R, T_prev)
        y_hat = np.einsum("ni,nij->nj", phi, self.a)
        yaw_d = np.zeros(self.n) if yaw_d is None else yaw_d
        f_d = self.outer(quad.p, v, p_d, v_d, a_d) - y_hat
        u = geometric_inner(f_d, yaw_d, R, quad.omega, self.g)
        T = np.clip(u, 0, NOM.umax).sum(1)
        self._T_last = T
        self.prev_v = v.copy()
        self.prev_phi = self._phi(v, R, T)
        self.prev_nom = np.array([0, 0, -G]) + (T / NOM.m)[:, None] * R[:, :, 2]
        return u


def load_basis(path) -> Basis:
    ck = torch.load(path, map_location="cpu")
    b = Basis(ck["h"])
    b.load_state_dict(ck["state"])
    return b
