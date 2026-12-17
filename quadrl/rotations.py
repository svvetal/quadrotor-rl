"""Batched quaternion helpers (w, x, y, z), matching course_sim/math_utils.py."""

import numpy as np


def qmul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, v1 = q1[..., :1], q1[..., 1:]
    w2, v2 = q2[..., :1], q2[..., 1:]
    w = w1 * w2 - np.sum(v1 * v2, axis=-1, keepdims=True)
    v = w1 * v2 + w2 * v1 + np.cross(v1, v2)
    return np.concatenate([w, v], axis=-1)


def qexp_pure(v: np.ndarray) -> np.ndarray:
    """exp of a pure quaternion (0, v)."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    s = np.where(n > 1e-12, np.sin(n) / np.maximum(n, 1e-12), 1.0)
    return np.concatenate([np.cos(n), v * s], axis=-1)


def qintegrate(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    return qmul(q, qexp_pure(omega * dt / 2.0))


def qtoR(q: np.ndarray) -> np.ndarray:
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 2 * (q0 * q0 + q1 * q1) - 1
    R[..., 0, 1] = 2 * (q1 * q2 - q0 * q3)
    R[..., 0, 2] = 2 * (q1 * q3 + q0 * q2)
    R[..., 1, 0] = 2 * (q1 * q2 + q0 * q3)
    R[..., 1, 1] = 2 * (q0 * q0 + q2 * q2) - 1
    R[..., 1, 2] = 2 * (q2 * q3 - q0 * q1)
    R[..., 2, 0] = 2 * (q1 * q3 - q0 * q2)
    R[..., 2, 1] = 2 * (q2 * q3 + q0 * q1)
    R[..., 2, 2] = 2 * (q0 * q0 + q3 * q3) - 1
    return R


def vee(M: np.ndarray) -> np.ndarray:
    return np.stack([M[..., 2, 1], M[..., 0, 2], M[..., 1, 0]], axis=-1)


def random_tilt_quat(rng: np.random.Generator, n: int, max_tilt: float, max_yaw: float = np.pi) -> np.ndarray:
    """Random attitude: yaw uniform in +-max_yaw, tilt axis random in the xy plane, angle <= max_tilt."""
    yaw = rng.uniform(-max_yaw, max_yaw, n)
    qy = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    ang = rng.uniform(0, max_tilt, n)
    ax = rng.uniform(0, 2 * np.pi, n)
    qt = np.stack([np.cos(ang / 2), np.cos(ax) * np.sin(ang / 2), np.sin(ax) * np.sin(ang / 2), 0 * ang], -1)
    return qmul(qt, qy)
