"""One-line-per-controller robustness summary across the stress suite (Stage 4).

Mean RMSE over flights that did not crash is misleading, so we report the crash rate and the median
RMSE over (task, condition) cells, for tasks helix, figure8, random and the 6 off-nominal conditions.

    python scripts/aggregate.py > results/summary_final.md
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TASKS = ["helix", "figure8", "random"]
STRESS = ["dr_random", "course_tv_wind", "strong_wind", "payload_1.4x", "weak_motor_0.7", "delay_30ms_lag_40ms"]
BASE = ["cascaded_pd", "cascaded_pid", "l1_adaptive", "neural_fly"]
RUNS = [("ppo_ctbr_s0", "PPO thrust+rates, nominal"), ("sac_srt_s0", "SAC rotor thrusts, nominal"),
        ("ppo_srt_dr_s0", "PPO rotor thrusts, DR"), ("ppo_ctbr_dr_s0", "PPO thrust+rates, DR"),
        ("sac_srt_dr_s0", "SAC rotor thrusts, DR"), ("sac_srt_l1_s0", "SAC rotor thrusts, DR + L1 input"),
        ("ppo_srt_l1_s0", "PPO rotor thrusts, DR + L1 input"), ("ppo_ctbr_l1_s0", "PPO thrust+rates, DR + L1 input"),
        ("ppo_srt_rma_s0", "RMA teacher (privileged), rotor thrusts"), ("ppo_ctbr_rma_s0", "RMA teacher (privileged), thrust+rates"),
        ("ppo_srt_rma_student_s0", "RMA student (history only), rotor thrusts"),
        ("ppo_ctbr_rma_student_s0", "RMA student (history only), thrust+rates")]


def row(get):
    def stats(conds):
        cells = [get(t, c) for t in TASKS for c in conds]
        cells = [x for x in cells if x]
        if not cells:
            return None
        crash = np.mean([x["crash_rate"] for x in cells])
        return crash, float(np.median([x["rmse"] for x in cells]))
    return stats(["nominal"]), stats(STRESS), stats(["dr_random"])


def main():
    base = {}
    for f in (ROOT / "results" / "baselines").glob("*.json"):
        base.update(json.loads(f.read_text()))
    lines = ["| controller | nominal: crash / median RMSE | stress (6 conditions): crash / median RMSE | random physics (DR): crash / median RMSE |",
             "|---|---|---|---|"]
    fmt = lambda s: "n/a" if s is None else f"{100 * s[0]:.0f}% / {s[1]:.3f} m"  # noqa: E731
    for b in BASE:
        r = row(lambda t, c: base.get(f"{b}|{t}|{c}"))
        lines.append(f"| {b} (classical) | " + " | ".join(map(fmt, r)) + " |")
    for name, label in RUNS:
        p = ROOT / "results" / "policies" / f"{name}__all.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        r = row(lambda t, c: d.get(f"{t}|{c}"))
        lines.append(f"| {label} (`{name}`) | " + " | ".join(map(fmt, r)) + " |")
    print("Crash rate averaged over tasks helix, figure-8 and random (10/10/20 flights) and median position RMSE over\n"
          "(task, condition) cells. Stress = " + ", ".join(STRESS) + ". Fast figure-8 is excluded (everything crashes).\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
