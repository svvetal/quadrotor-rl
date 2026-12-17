"""Stage 5 classical baseline: cubic-spline reference through the gates, tracked by the cascaded PD
controller; shrink the segment time until the drone no longer passes every gate."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from quadrl.controllers import Cascaded, L1Adaptive  # noqa: E402
from quadrl.dynamics import NOM  # noqa: E402
from quadrl.racing import TRACK, RaceVecEnv, spline_through_gates  # noqa: E402


def fly(seg_time, ctl_cls, n=10, laps=2):
    f, T_lap = spline_through_gates(laps, seg_time)
    env = RaceVecEnv(n, laps=laps, seed=123, auto_reset=False, random_start=False)
    env.reset()
    p0, v0, _ = f(0.0)
    env.quad.p[:] = p0
    env.quad.v[:] = v0
    ctl = ctl_cls(n)
    res = [None] * n
    for k in range(env.max_steps):
        t = k * NOM.dt
        p, v, a = f(t)
        u = ctl(env.quad, np.tile(p, (n, 1)), np.tile(v, (n, 1)), np.tile(a, (n, 1)))
        _, _, done, infos = env.advance(np.clip(u, 0, NOM.umax), env.last_a)
        for i in np.flatnonzero(done):
            if res[i] is None:
                res[i] = infos[i]["episode"]
        if all(r is not None for r in res):
            break
    fin = [r for r in res if r and r["finished"]]
    return {"seg_time": seg_time, "finish_rate": len(fin) / n,
            "lap_time": float(np.mean([r["time"] for r in fin]) / laps) if fin else None,
            "mean_gates": float(np.mean([(r or {"gates": 0})["gates"] for r in res]))}


def main():
    out = {}
    for name, cls in [("cascaded_pd", Cascaded), ("l1_adaptive", L1Adaptive)]:
        rows = [fly(st, cls) for st in np.arange(2.0, 0.35, -0.05)]
        ok = [r for r in rows if r["finish_rate"] >= 0.9]
        best = min(ok, key=lambda r: r["lap_time"]) if ok else None
        out[name] = {"best": best, "sweep": rows}
        print(name, "fastest reliable lap:", best)
    p = ROOT / "results" / "race"
    p.mkdir(parents=True, exist_ok=True)
    (p / "baseline.json").write_text(json.dumps(out, indent=1))
    print("track length per lap (m, straight lines):",
          round(float(np.sum(np.linalg.norm(np.roll(TRACK[:, :3], -1, 0) - TRACK[:, :3], axis=1))), 2))


if __name__ == "__main__":
    main()
