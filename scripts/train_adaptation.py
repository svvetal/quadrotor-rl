"""RMA phase 2: train the adaptation module phi(history) -> z for a frozen RMA teacher.

    python scripts/train_adaptation.py --teacher runs/ppo_srt_rma_s0 --name ppo_srt_rma_student_s0

Data is collected with the *student* acting (as in RMA), in the same randomised env the teacher
was trained in; the loss is || phi(history) - mu(privileged) ||^2. Writes runs/<name>/adapt.pt,
eval_log.csv and config.json.
"""
import argparse
import csv
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from quadrl.env import DR_WIND, EnvConfig, QuadVecEnv  # noqa: E402
from quadrl.evaluate import make_eval_env, run  # noqa: E402
from quadrl.rma import AdaptationModule, Student  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", type=pathlib.Path, required=True, help="run dir of an --rma --obs priv PPO run")
    ap.add_argument("--hist-len", type=int, default=30)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--rollout", type=int, default=200)
    ap.add_argument("--buffer-iters", type=int, default=5)
    ap.add_argument("--grad-steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)

    tcfg = json.loads((a.teacher / "config.json").read_text())
    action = tcfg.get("action", "srt")
    teacher = PPO.load(a.teacher / "best_model", device="cpu")
    adapt = AdaptationModule(a.hist_len)
    student = Student(teacher, adapt)
    opt = torch.optim.Adam(adapt.parameters(), lr=1e-3)
    cfg = EnvConfig(obs="hist_priv", hist_len=a.hist_len, dr=True, wind=DR_WIND, action=action)
    env = QuadVecEnv(a.n_envs, cfg, seed=a.seed + 1)
    obs = env.reset()
    buf_x, buf_z = [], []
    scen = [("helix", "nominal"), ("random", "nominal"), ("random", "dr_random"), ("helix", "course_tv_wind")]
    f = open(out / "eval_log.csv", "w", newline="")  # noqa: SIM115
    w = csv.writer(f)
    w.writerow(["iter", "env_steps", "minutes", "z_mse", "score"] + [f"{t}|{c}|{m}" for t, c in scen for m in ("rmse", "crash")])
    (out / "config.json").write_text(json.dumps(dict(vars(a), teacher=str(a.teacher), action=action), indent=1))
    t0, best = time.time(), np.inf
    for it in range(1, a.iters + 1):
        xs, zs = [], []
        for _ in range(a.rollout):
            o = torch.as_tensor(obs)
            from quadrl.rma import split_hist_priv
            _, _, hist = split_hist_priv(o, a.hist_len)
            xs.append(hist.clone())
            zs.append(student.teacher_z(o))
            obs, _, _, _ = env.step(student.act(obs))
        buf_x.append(torch.cat(xs))
        buf_z.append(torch.cat(zs))
        buf_x, buf_z = buf_x[-a.buffer_iters:], buf_z[-a.buffer_iters:]
        X, Z = torch.cat(buf_x), torch.cat(buf_z)
        losses = []
        for _ in range(a.grad_steps):
            idx = torch.randint(0, len(X), (a.batch,))
            loss = torch.mean((adapt(X[idx]) - Z[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if it % a.eval_every == 0 or it == a.iters:
            row, score = [], 0.0
            for task, cond in scen:
                r = run(make_eval_env(task, cond, obs="hist_priv", hist_len=a.hist_len, episode_s=6.0, action=action),
                        student.act)
                row += [round(r["rmse"], 4), round(r["crash_rate"], 3)]
                score += r["rmse"] + r["crash_rate"]
            score /= len(scen)
            mins = (time.time() - t0) / 60
            w.writerow([it, it * a.n_envs * a.rollout, round(mins, 1), round(float(np.mean(losses)), 5), round(score, 4)] + row)
            f.flush()
            print(f"iter {it} {mins:.1f} min z_mse {np.mean(losses):.4f} score {score:.4f} {row}", flush=True)
            if score < best:
                best = score
                torch.save(adapt.state_dict(), out / "adapt.pt")
    torch.save(adapt.state_dict(), out / "adapt_final.pt")
    (out / "DONE").write_text("ok\n")
    print("done; best score", best)


if __name__ == "__main__":
    main()
