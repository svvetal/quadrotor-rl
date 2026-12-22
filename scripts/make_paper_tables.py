"""Print the two generated table bodies of paper/corl/report.tex (Table 2 and the appendix suite).

    python scripts/make_paper_tables.py
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import aggregate as ag

ROOT = pathlib.Path(__file__).resolve().parents[1]
G = [("Classical", [("Cascaded PD", "cascaded_pd"), ("PD + integral", "cascaded_pid"), (r"\lone{} adaptive", "l1_adaptive"),
                    ("Neural-Fly-style", "neural_fly")]),
     ("Fixed physics", [("PPO, rates", "ppo_ctbr_s0"), ("SAC, rotors", "sac_srt_s0")]),
     ("DR", [("PPO, rates", "ppo_ctbr_dr_s0"), ("PPO, rotors", "ppo_srt_dr_s0"), ("SAC, rotors", "sac_srt_dr_s0")]),
     (r"DR + \lone{} input", [("PPO, rates", "ppo_ctbr_l1_s0"), ("PPO, rotors", "ppo_srt_l1_s0"), ("SAC, rotors", "sac_srt_l1_s0")]),
     ("RMA", [(r"Teacher$^\dagger$, rates", "ppo_ctbr_rma_s0"), (r"Teacher$^\dagger$, rotors", "ppo_srt_rma_s0"),
              ("Student, rates", "ppo_ctbr_rma_student_s0"), ("Student, rotors", "ppo_srt_rma_student_s0")])]


def body(cells):
    vals = {k: cells(k) for _, r in G for _, k in r}
    n = len(next(iter(vals.values())))
    best = [min(v[i][0] for k, v in vals.items() if not k.endswith("rma_s0")) for i in range(n)]
    out = []
    for g, rows in G:
        for j, (lab, k) in enumerate(rows):
            c = [rf"\best{{{t}}}" if x == best[i] and not k.endswith("rma_s0") and t[0] != "@" else t.lstrip("@") for i, (x, t) in enumerate(vals[k])]
            out.append((rf"\multirow{{{len(rows)}}}{{*}}{{{g}}}" if j == 0 else "") + f" & {lab} & " + " & ".join(c) + r"\\")
        out.append(r"\midrule")
    return "\n".join(out[:-1])


def tasks():
    m = json.loads((ROOT / "results/robustness/montecarlo.json").read_text())
    return body(lambda k: [(m[k][t]["crash_rate"], f"{100 * m[k][t]['crash_rate']:.1f}") for t in ("helix", "figure8", "random", "all")]
                + [(m[k]["all"]["rmse_completed_q25_q50_q75"][1], f"{100 * m[k]['all']['rmse_completed_q25_q50_q75'][1]:.1f}")])


def suite():
    base = json.loads((ROOT / "results/baselines/all.json").read_text())

    def cells(k):
        p = ROOT / "results/policies" / f"{k}__all.json"
        d = json.loads(p.read_text()) if p.exists() else None
        return [(0, f"@{100 * c:.0f}\\% / {e:.3f}") for c, e in ag.row(lambda t, c: d.get(f"{t}|{c}") if d else base.get(f"{k}|{t}|{c}"))]
    return body(cells)


if __name__ == "__main__":
    print("%TASKTABLE\n" + tasks() + "\n%SUITETABLE\n" + suite())
