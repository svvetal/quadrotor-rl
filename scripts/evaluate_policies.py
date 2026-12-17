"""Evaluate trained policies (and the classical baselines) on the full suite.

    python scripts/evaluate_policies.py runs/ppo_srt_s0 runs/ppo_ctbr_dr_s0 ...
    python scripts/evaluate_policies.py --all            # every finished run in runs/
    python scripts/evaluate_policies.py --all --conditions all   # + Stage 4 stress conditions

Handles plain PPO/SAC runs (best_model.zip) and RMA students (adapt.pt + teacher). Writes
results/policies/<run>__<conditions>.json and prints one line per task x condition.
"""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402

from quadrl.evaluate import CONDITIONS, TASKS, make_eval_env, run, sb3_actor  # noqa: E402
from quadrl.rma import AdaptationModule, Student  # noqa: E402

SETS = {
    "stage1": ["nominal", "course_const_wind", "course_tv_wind"],
    "stage2": ["nominal", "course_const_wind", "course_tv_wind", "dr_random"],
    "all": list(CONDITIONS),
}


def load(run_dir: pathlib.Path):
    cfg = json.loads((run_dir / "config.json").read_text())
    if (run_dir / "adapt.pt").exists():  # RMA student
        tdir = pathlib.Path(cfg["teacher"])
        tdir = tdir if tdir.is_absolute() else ROOT / tdir
        teacher = PPO.load(tdir / "best_model", device="cpu")
        ad = AdaptationModule(cfg["hist_len"])
        ad.load_state_dict(torch.load(run_dir / "adapt.pt", map_location="cpu"))
        st = Student(teacher, ad)
        return st.act, "hist_priv", cfg["hist_len"], cfg.get("action", "srt")
    algo = PPO if cfg["algo"] == "ppo" else SAC
    model = algo.load(run_dir / "best_model", device="cpu")
    return sb3_actor(model), cfg["obs"], cfg.get("hist_len", 20), cfg.get("action", "srt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=pathlib.Path)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--conditions", default="stage2")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "policies")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    runs = a.runs
    if a.all:
        runs = sorted(d for d in (ROOT / "runs").iterdir()
                      if not d.name.startswith("smoke") and ((d / "best_model.zip").exists() or (d / "adapt.pt").exists()))
    conds = SETS.get(a.conditions, a.conditions.split(","))
    a.out.mkdir(parents=True, exist_ok=True)
    for rd in runs:
        act, obs, hl, action = load(rd)
        res = {}
        for cond in conds:
            for task in TASKS:
                r = run(make_eval_env(task, cond, obs=obs, hist_len=hl, action=action), act)
                res[f"{task}|{cond}"] = r
                print(f"{rd.name:28s} {task:13s} {cond:20s} rmse {r['rmse']:.3f} late {r['rmse_late']:.3f} crash {r['crash_rate']:.2f}",
                      flush=True)
        (a.out / f"{rd.name}__{a.conditions}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
