"""Batched reference trajectories with analytic velocity and acceleration.

Every trajectory is written as   p(t) = c + l t + sum_k A_k sin(w_k t + phi_k)   per axis, which covers
hover / setpoints (A = 0), the course helix, figure-8s and random smooth curves, and gives exact
v_d and a_d (needed by the cascaded controller's feed-forward and by the policy's observation).
"""

from __future__ import annotations

import numpy as np

K = 3  # sinusoid components per axis


class TrajBatch:
    def __init__(self, n: int):
        self.n = n
        self.c = np.zeros((n, 3))
        self.l = np.zeros((n, 3))
        self.A = np.zeros((n, 3, K))
        self.w = np.zeros((n, 3, K))
        self.phi = np.zeros((n, 3, K))
        self.kind = np.zeros(n, dtype=int)

    def eval(self, t: np.ndarray, idx=slice(None)):
        """p, v, a at times t (shape (m,) for rows idx)."""
        tt = np.asarray(t)[:, None, None]
        A, w, ph = self.A[idx], self.w[idx], self.phi[idx]
        arg = w * tt + ph
        s, co = np.sin(arg), np.cos(arg)
        p = self.c[idx] + self.l[idx] * np.asarray(t)[:, None] + np.sum(A * s, -1)
        v = self.l[idx] + np.sum(A * w * co, -1)
        a = -np.sum(A * w * w * s, -1)
        return p, v, a

    def set_rows(self, idx, other: "TrajBatch") -> None:
        for k in ("c", "l", "A", "w", "phi", "kind"):
            getattr(self, k)[idx] = getattr(other, k)


KINDS = ["hover", "helix", "figure8", "random"]


def sample(rng: np.random.Generator, n: int, mix=(0.2, 0.3, 0.2, 0.3), a_max: float = 6.0) -> TrajBatch:
    """Random training trajectories. Peak reference acceleration is kept under ``a_max`` (m/s^2)."""
    tb = TrajBatch(n)
    kinds = rng.choice(len(KINDS), size=n, p=np.asarray(mix) / np.sum(mix))
    tb.kind[:] = kinds
    for i in range(n):
        k = KINDS[kinds[i]]
        if k == "hover":
            tb.c[i] = rng.uniform(-1, 1, 3)
        elif k == "helix":
            r = rng.uniform(0.3, 1.2)
            w = rng.uniform(0.5, min(2.5, np.sqrt(a_max / r)))
            sgn = rng.choice([-1, 1])
            # x = r sin(wt), y = r cos(wt) - r (course form, optionally reversed), z climbs
            tb.A[i, 0, 0], tb.w[i, 0, 0] = r, sgn * w
            tb.A[i, 1, 0], tb.w[i, 1, 0], tb.phi[i, 1, 0] = r, sgn * w, np.pi / 2
            tb.c[i, 1] = -r
            tb.l[i, 2] = rng.uniform(-0.5, 0.5)
            th = rng.uniform(0, 2 * np.pi)  # random rotation about z
            tb.A[i, :2], tb.c[i, :2] = _rot_xy(tb.A[i, :2], th, tb.phi[i, :2], tb.w[i, :2]), _rotv(tb.c[i, :2], th)
        elif k == "figure8":
            a, b = rng.uniform(0.5, 1.5), rng.uniform(0.3, 1.0)
            w = rng.uniform(0.5, min(2.0, np.sqrt(a_max / max(a, 4 * b))))
            tb.A[i, 0, 0], tb.w[i, 0, 0] = a, w
            tb.A[i, 1, 0], tb.w[i, 1, 0] = b, 2 * w
            tb.A[i, 2, 0], tb.w[i, 2, 0] = rng.uniform(0, 0.4), w
            tb.phi[i, 2, 0] = rng.uniform(0, 2 * np.pi)
        else:  # random smooth: sum of sinusoids, rescaled to the acceleration budget
            tb.A[i] = rng.uniform(0, 1.0, (3, K)) * np.array([[1.0], [1.0], [0.4]])
            tb.w[i] = rng.uniform(0.3, 2.0, (3, K))
            tb.phi[i] = rng.uniform(0, 2 * np.pi, (3, K))
            peak = np.sqrt(np.sum(np.sum(tb.A[i] * tb.w[i] ** 2, -1) ** 2))
            if peak > a_max:
                tb.A[i] *= a_max / peak
        # start the reference near the origin so all episodes live in a similar region
        p0, _, _ = tb.eval(np.zeros(1), [i])
        if k != "hover":
            tb.c[i] -= p0[0]
    return tb


def _rotv(xy, th):
    c, s = np.cos(th), np.sin(th)
    return np.array([c * xy[0] - s * xy[1], s * xy[0] + c * xy[1]])


def _rot_xy(A, th, phi, w):
    """Rotate a planar single-component sinusoid pair (x, y) by th. Returns new amplitudes; the
    phases are folded in by writing x', y' as combinations, which for the helix (90 deg apart,
    same frequency) is the same as shifting both phases by -th."""
    phi[0, 0] -= th * np.sign(w[0, 0])
    phi[1, 0] -= th * np.sign(w[1, 0])
    return A


# ------------------------------------------------------------------ fixed evaluation set

def course_setpoint(n=1, target=(1.0, 1.0, 1.0)) -> TrajBatch:
    tb = TrajBatch(n)
    tb.c[:] = target
    return tb


def course_helix(n=1) -> TrajBatch:
    """p = [sin 2t, cos 2t - 1, 0.5 t] (16-665 Part B)."""
    tb = TrajBatch(n)
    tb.A[:, 0, 0], tb.w[:, 0, 0] = 1.0, 2.0
    tb.A[:, 1, 0], tb.w[:, 1, 0], tb.phi[:, 1, 0] = 1.0, 2.0, np.pi / 2
    tb.c[:, 1] = -1.0
    tb.l[:, 2] = 0.5
    return tb


def figure8(n=1) -> TrajBatch:
    """x = sin t, y = 0.5 sin 2t at constant height (3D version of the 16-665 Part A figure-8)."""
    tb = TrajBatch(n)
    tb.A[:, 0, 0], tb.w[:, 0, 0] = 1.0, 1.0
    tb.A[:, 1, 0], tb.w[:, 1, 0] = 0.5, 2.0
    return tb


def fast_figure8(n=1) -> TrajBatch:
    """Faster, 3D figure-8 (x = 1.2 sin 1.8t, y = 0.6 sin 3.6t, z = 0.3 sin 1.8t), peak accel about 8 m/s^2."""
    tb = TrajBatch(n)
    tb.A[:, 0, 0], tb.w[:, 0, 0] = 1.2, 1.8
    tb.A[:, 1, 0], tb.w[:, 1, 0] = 0.6, 3.6
    tb.A[:, 2, 0], tb.w[:, 2, 0] = 0.3, 1.8
    return tb


def random_eval(n=20, seed=1234) -> TrajBatch:
    return sample(np.random.default_rng(seed), n, mix=(0, 0, 0, 1))
