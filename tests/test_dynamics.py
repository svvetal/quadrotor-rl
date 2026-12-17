"""Batched sim vs the course sim (noise off, nominal parameters): states must match to 1e-9."""
import pathlib
import sys
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "course_sim"))
for mod in ("meshcat", "meshcat.geometry", "meshcat.transformations"):  # visualiser not needed
    sys.modules.setdefault(mod, types.ModuleType(mod))

import quadrotor as course  # noqa: E402

from quadrl.dynamics import BatchQuad  # noqa: E402


def test_matches_course_open_loop():
    ref = course.Quadrotor()
    ref.sigma_t = ref.sigma_r = 0.0
    bq = BatchQuad(1, noise=False)
    u = np.array([0.006, 0.008, 0.010, 0.012]) * 9.81  # course Problem B-1 input
    for _ in range(21):
        ref.dynamics(u.copy())
        bq.step(u[None])
    assert np.allclose(bq.p[0], ref.p, atol=1e-9)
    assert np.allclose(bq.v[0], ref.v, atol=1e-9)
    assert np.allclose(bq.omega[0], ref.omega, atol=1e-9)
    assert np.allclose(np.abs(bq.q[0]), np.abs(ref.q / np.linalg.norm(ref.q)), atol=1e-9)
    print("course B-1 after 21 steps: p", ref.p, "omega", ref.omega)


if __name__ == "__main__":
    test_matches_course_open_loop()
    print("ok")
