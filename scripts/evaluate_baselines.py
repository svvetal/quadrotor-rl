"""Evaluate the classical controllers on the fixed suite.

    python scripts/evaluate_baselines.py                       # Stage 0 conditions
    python scripts/evaluate_baselines.py --conditions all      # + DR and Stage 4 stress conditions

Writes results/baselines/<conditions>.json and prints a table.
"""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quadrl.controllers import BASELINES  # noqa: E402
from quadrl.evaluate import CONDITIONS, TASKS, make_eval_env, run  # noqa: E402

STAGE0 = ["nominal", "course_const_wind", "course_tv_wind"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="stage0", help="stage0 | all | comma list")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "baselines")
    a = ap.parse_args()
    conds = STAGE0 if a.conditions == "stage0" else list(CONDITIONS) if a.conditions == "all" else a.conditions.split(",")
    res = {}
    t0 = time.time()
    ctrls = dict(BASELINES)
    basis_path = ROOT / "results" / "neuralfly" / "basis.pt"
    if basis_path.exists():
        from quadrl.neuralfly import NeuralFly, load_basis
        basis = load_basis(basis_path)
        ctrls["neural_fly"] = lambda n: NeuralFly(n, basis)
    for name, cls in ctrls.items():
        for cond in conds:
            for task in TASKS:
                env = make_eval_env(task, cond)
                r = run(env, None, controller=cls(env.num_envs))
                res[f"{name}|{task}|{cond}"] = r
                print(f"{name:13s} {task:13s} {cond:20s} rmse {r['rmse']:.3f}  late {r['rmse_late']:.3f}  crash {r['crash_rate']:.2f}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.conditions.replace(',', '_')}.json").write_text(json.dumps(res, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
