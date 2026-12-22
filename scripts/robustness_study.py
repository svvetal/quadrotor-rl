"""Large-sample robustness study on the saved checkpoints (no training).

The fixed suite in quadrl/evaluate.py uses 10-20 flights per cell, which is enough to rank controllers
but leaves wide error bars on crash rates. This script re-tests the main controllers on many more flights,
with trajectories, physics and seeds that were not used for training or checkpoint selection.

    python scripts/robustness_study.py montecarlo   # random physics, 500 flights x 3 tasks per controller
    python scripts/robustness_study.py sweeps       # payload and actuation-delay sweeps
    python scripts/robustness_study.py pickup       # mass step in mid-flight + RMA latent
    python scripts/robustness_study.py race         # 1000 races per racer

Every controller sees the same trajectories, physics, wind and noise seeds. Writes results/robustness/*.json.
"""
import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quadrl import trajectories as trj  # noqa: E402
from quadrl.controllers import BASELINES  # noqa: E402
from quadrl.dynamics import NOM, Params, WindConfig  # noqa: E402
from quadrl.env import DR_RANGES, DR_WIND, EnvConfig, QuadVecEnv, sample_params  # noqa: E402

OUT = ROOT / "results" / "robustness"
SEED = 20_000  # far from the training / validation seeds (0, 100, 1234)
CLASSICAL = ["cascaded_pd", "cascaded_pid", "l1_adaptive", "neural_fly"]
LEARNED = ["ppo_ctbr_s0", "ppo_ctbr_dr_s0", "ppo_ctbr_l1_s0", "ppo_ctbr_rma_s0", "ppo_ctbr_rma_student_s0",
           "ppo_srt_rma_student_s0", "sac_srt_s0", "ppo_srt_dr_s0", "sac_srt_dr_s0", "sac_srt_l1_s0", "ppo_srt_l1_s0",
           "ppo_srt_rma_s0"]
SWEEP = ["cascaded_pd", "l1_adaptive", "ppo_ctbr_s0", "ppo_ctbr_dr_s0", "ppo_ctbr_l1_s0", "ppo_ctbr_rma_student_s0"]
MASS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6]
DELAY = [0, 1, 2, 3, 4]  # control steps of 10 ms


def references(task, n):
    if task == "random":
        return trj.sample(np.random.default_rng(SEED + 1), n, mix=(0, 0, 0, 1))
    one = {"helix": trj.course_helix, "figure8": trj.figure8, "hover": lambda k: trj.course_setpoint(k, (0, 0, 1))}
    return one[task](n)


def controller(name, n):
    if name == "neural_fly":
        from quadrl.neuralfly import NeuralFly, load_basis
        return NeuralFly(n, load_basis(ROOT / "results" / "neuralfly" / "basis.pt"))
    return BASELINES[name](n)


def fly(name, task, params, wind, seconds=3 * np.pi, on_step=None, probe=None):
    """Fly every row of ``params`` once. Returns per-flight crash flag, RMSE (until crash) and the error trace."""
    n = len(params.m)
    kw = dict(episode_s=seconds, wind=wind, fixed_traj=references(task, n), fixed_params=params, exact_start=True,
              auto_reset=False)
    act = ctl = None
    if name in CLASSICAL:
        env, ctl = QuadVecEnv(n, EnvConfig(**kw), seed=SEED + 2), controller(name, n)
    else:
        from evaluate_policies import load
        act, obs_mode, hl, action = load(ROOT / "runs" / name)
        env = QuadVecEnv(n, EnvConfig(obs=obs_mode, hist_len=hl, action=action, **kw), seed=SEED + 2)
    obs = env.reset()
    if ctl:
        ctl.reset()
    alive, sq, cnt, trace, probes, pos = np.ones(n, bool), np.zeros(n), np.zeros(n), [], [], []
    for k in range(env.max_steps):
        if on_step:
            on_step(env, k)
        if probe:
            probes.append(probe(act, obs))
        if ctl:
            obs, _, done, infos = env.step_thrust(ctl(env.quad, *env.traj.eval(env.t)))
        else:
            obs, _, done, infos = env.step(act(obs))
        for i in np.flatnonzero(done):
            if infos[i]["episode"]["crash"]:
                alive[i] = False
        e = np.linalg.norm(env.quad.p - env.traj.eval(env.t)[0], axis=1)
        sq += np.where(alive, e ** 2, 0)
        cnt += alive
        trace.append(np.where(alive, e, np.nan))
        pos.append((env.quad.p.copy(), env.quad.q.copy(), env.traj.eval(env.t)[0]))
    return {"crash": ~alive, "rmse": np.sqrt(sq / np.maximum(cnt, 1)), "trace": np.array(trace), "probe": probes,
            "pos": pos}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, c - h)), float(min(1, c + h))]


def summary(crash, rmse):
    ok = rmse[~crash]
    n, k = len(crash), int(crash.sum())
    q = np.percentile(ok, [25, 50, 75]).tolist() if len(ok) else [None] * 3
    return {"n": n, "crashes": k, "crash_rate": k / n, "crash_ci95": wilson(k, n),
            "rmse_completed_q25_q50_q75": q}


def mc_job(a):
    name, task, n = a
    torch.set_num_threads(1)
    r = fly(name, task, sample_params(np.random.default_rng(SEED), n, DR_RANGES, True), DR_WIND)
    return name, task, r["crash"], r["rmse"]


def sweep_job(a):
    name, kind, val, n = a
    torch.set_num_threads(1)
    P = Params.nominal(n)
    if kind == "mass":
        P.m *= val
    else:
        P.delay[:] = val
    r = fly(name, "random", P, WindConfig())
    return name, kind, val, summary(r["crash"], r["rmse"])


def pool(fn, jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(fn, jobs):
            print(*[x for x in r if isinstance(x, (str, int, float))], flush=True)
            yield r


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))


def montecarlo(a):
    out = {}
    for name, task, crash, rmse in pool(mc_job, [(c, t, a.n) for c in CLASSICAL + LEARNED
                                                 for t in ("helix", "figure8", "random")], a.workers):
        out.setdefault(name, {})[task] = (crash, rmse)
    res = {}
    for name, d in out.items():
        res[name] = {t: summary(*v) for t, v in d.items()}
        res[name]["all"] = summary(np.concatenate([v[0] for v in d.values()]), np.concatenate([v[1] for v in d.values()]))
        print(name, res[name]["all"])
    # error compared on the same flights: only those that both controllers of a pair complete
    flat = {n: [np.concatenate([v[i] for v in d.values()]) for i in (0, 1)] for n, d in out.items()}
    pairs = {}
    for c in CLASSICAL:
        for p in LEARNED:
            ok = ~flat[c][0] & ~flat[p][0]
            pairs[f"{p} vs {c}"] = {"n": int(ok.sum()), "median_rmse_learned": float(np.median(flat[p][1][ok])),
                                    "median_rmse_classical": float(np.median(flat[c][1][ok])),
                                    "only_classical_crashed": int((flat[c][0] & ~flat[p][0]).sum()),
                                    "only_learned_crashed": int((~flat[c][0] & flat[p][0]).sum()),
                                    "learned_more_accurate": float(np.mean(flat[p][1][ok] < flat[c][1][ok]))}
    save("montecarlo", res)
    save("montecarlo_paired", pairs)


def sweeps(a):
    jobs = [(c, "mass", m, a.n) for c in SWEEP for m in MASS] + [(c, "delay", d, a.n) for c in SWEEP for d in DELAY]
    out = {}
    for name, kind, val, s in pool(sweep_job, jobs, a.workers):
        out.setdefault(kind, {}).setdefault(name, {})[str(val)] = s
    save("sweeps", out)


T_PICK, T_DROP, PICK_SCALE = 4.0, 9.0, 1.25


def pickup_rollout(name, task="hover", n=50, seconds=13.0):
    """Payload attached at T_PICK and released at T_DROP; the controller is told nothing."""
    def on_step(env, k):
        t = k * NOM.dt
        env.quad.params.m[:] = NOM.m * (PICK_SCALE if T_PICK <= t < T_DROP else 1.0)

    def latent(act, obs):
        st = act.__self__
        o = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            return (st.adapt(o[:, -19 * st.hist_len:]).mean(0).numpy(), st.teacher_z(o).mean(0).numpy())
    return fly(name, task, Params.nominal(n), WindConfig(), seconds, on_step, latent if "student" in name else None)


def pickup(a):
    out = {"t_pick": T_PICK, "t_drop": T_DROP, "mass_scale": PICK_SCALE, "dt": NOM.dt, "n": 50}
    for task in ("hover", "figure8"):
        for name in SWEEP:
            r = pickup_rollout(name, task)
            k0, k1 = int(T_PICK / NOM.dt), int(T_DROP / NOM.dt)
            late = np.sqrt(np.nanmean(r["trace"][k1 - 200:k1] ** 2))
            before = np.sqrt(np.nanmean(r["trace"][k0 - 200:k0] ** 2))
            d = {"crashes": int(r["crash"].sum()), "rmse_before": float(before),
                 "peak_mean_error": float(np.nanmax(np.nanmean(r["trace"][k0:k1], 1))), "rmse_loaded_steady": float(late),
                 "mean_error": np.nanmean(r["trace"], 1)[::2].round(4).tolist()}
            if r["probe"]:
                d["z_hat"] = np.array([p[0] for p in r["probe"]])[::2].round(4).tolist()
                d["z_teacher"] = np.array([p[1] for p in r["probe"]])[::2].round(4).tolist()
            out.setdefault(task, {})[name] = d
            print(task, name, {k: v for k, v in d.items() if not isinstance(v, list)}, flush=True)
    save("pickup", out)


def race(a):
    from evaluate_race import race_baseline, race_policy
    from stable_baselines3 import PPO
    out, n = {}, 1000
    for dr in (False, True):
        c = "random_physics" if dr else "nominal"
        for seg in (0.85, 1.0):
            out.setdefault(f"spline_pd_{seg}", {})[c] = race_baseline(seg, n, 2, dr, SEED)
        for act in ("ctbr", "srt"):
            m = PPO.load(ROOT / "runs" / f"race_ppo_{act}_s0" / "best_model", device="cpu")
            out.setdefault(f"race_ppo_{act}_s0", {})[c] = race_policy(m, act, n, 2, dr, SEED)
    for k, v in out.items():
        print(k, v)
    save("race", {"n": n, "laps": 2, "racers": out})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["montecarlo", "sweeps", "pickup", "race"])
    ap.add_argument("--n", type=int, default=None, help="flights per cell (default 500 / 200)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.n = args.n or {"montecarlo": 500}.get(args.study, 200)
    globals()[args.study](args)
