"""Stage 5 evaluation: PPO racers (best and final checkpoints) vs the spline + cascaded PD baseline,
50 two-lap races each, nominal physics and with domain randomisation (mass, inertia, motors, lag, delay).

    python scripts/evaluate_race.py runs/race_ppo_ctbr_s0 runs/race_ppo_srt_s0
"""
import argparse
import json
import pathlib
import sys

import numpy as np
from stable_baselines3 import PPO

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from quadrl.controllers import Cascaded  # noqa: E402
from quadrl.dynamics import NOM  # noqa: E402
from quadrl.racing import RaceVecEnv, spline_through_gates  # noqa: E402


def _summ(res, laps):
    fin = [r for r in res if r and r["finished"]]
    t = [r["time"] / laps for r in fin]
    return {"finish_rate": len(fin) / len(res), "mean_gates": float(np.mean([(r or {"gates": 0})["gates"] for r in res])),
            "lap_time": float(np.mean(t)) if t else None, "lap_time_best": float(np.min(t)) if t else None}


def race_policy(model, action, n, laps, dr, seed):
    env = RaceVecEnv(n, action=action, laps=laps, seed=seed, dr=dr, auto_reset=False, random_start=False)
    obs, res = env.reset(), [None] * n
    for _ in range(env.max_steps):
        obs, _, done, infos = env.step(model.predict(obs, deterministic=True)[0])
        for i in np.flatnonzero(done):
            if res[i] is None:
                res[i] = infos[i]["episode"]
        if all(r is not None for r in res):
            break
    return _summ(res, laps)


def race_baseline(seg_time, n, laps, dr, seed):
    f, _ = spline_through_gates(laps, seg_time)
    env = RaceVecEnv(n, laps=laps, seed=seed, dr=dr, auto_reset=False, random_start=False)
    env.reset()
    p0, v0, _ = f(0.0)
    env.quad.p[:], env.quad.v[:] = p0, v0
    ctl, res = Cascaded(n), [None] * n
    for k in range(env.max_steps):
        p, v, a = f(k * NOM.dt)
        u = ctl(env.quad, np.tile(p, (n, 1)), np.tile(v, (n, 1)), np.tile(a, (n, 1)))
        _, _, done, infos = env.advance(np.clip(u, 0, NOM.umax), env.last_a)
        for i in np.flatnonzero(done):
            if res[i] is None:
                res[i] = infos[i]["episode"]
        if all(r is not None for r in res):
            break
    return _summ(res, laps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = {}
    for dr in (False, True):
        cond = "dr" if dr else "nominal"
        for seg in (0.85, 0.9, 1.0):  # 0.85 s/segment is the fastest the baseline finishes at nominal
            r = race_baseline(seg, a.n, a.laps, dr, a.seed)
            out.setdefault(f"spline_pd_seg{seg}", {})[cond] = r
            print(f"spline_pd seg {seg} {cond}: {r}", flush=True)
        for run in map(pathlib.Path, a.runs):
            cfg = json.loads((run / "config.json").read_text())
            for ck in ("best_model", "final_model"):
                if not (run / f"{ck}.zip").exists():
                    continue
                m = PPO.load(run / ck, device="cpu")
                r = race_policy(m, cfg["action"], a.n, a.laps, dr, a.seed)
                out.setdefault(f"{run.name}/{ck}", {})[cond] = r
                print(f"{run.name}/{ck} {cond}: {r}", flush=True)
    p = ROOT / "results" / "race" / "racers.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
