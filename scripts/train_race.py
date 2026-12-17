"""Stage 5: train a PPO gate-racing policy.

    python scripts/train_race.py --action ctbr --steps 60000000 --name race_ppo_ctbr_s0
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
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from quadrl.racing import RaceVecEnv  # noqa: E402


def evaluate_race(act, action, n=10, laps=2, seed=123):
    env = RaceVecEnv(n, action=action, laps=laps, seed=seed, auto_reset=False, random_start=False)
    obs = env.reset()
    res = [None] * n
    for _ in range(env.max_steps):
        obs, _, done, infos = env.step(act(obs))
        for i in np.flatnonzero(done):
            if res[i] is None:
                res[i] = infos[i]["episode"]
        if all(r is not None for r in res):
            break
    res = [r or {"finished": False, "gates": int(env.passed[i]), "time": np.nan, "crash": False} for i, r in enumerate(res)]
    fin = [r for r in res if r["finished"]]
    return {"finish_rate": len(fin) / n, "mean_gates": float(np.mean([r["gates"] for r in res])),
            "lap_time": float(np.mean([r["time"] for r in fin]) / laps) if fin else float("nan")}


class Cb(BaseCallback):
    def __init__(self, out, freq, action):
        super().__init__()
        self.out, self.freq, self.action, self.next, self.best, self.t0 = out, freq, action, freq, -np.inf, time.time()
        self.f = open(out / "eval_log.csv", "w", newline="")  # noqa: SIM115
        self.w = csv.writer(self.f)
        self.w.writerow(["steps", "minutes", "finish_rate", "mean_gates", "lap_time_s"])

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.freq
            self.evaluate()
        return True

    def evaluate(self):
        r = evaluate_race(lambda o: self.model.predict(o, deterministic=True)[0], self.action)
        m = (time.time() - self.t0) / 60
        self.w.writerow([self.num_timesteps, round(m, 1), r["finish_rate"], r["mean_gates"], round(r["lap_time"], 3)])
        self.f.flush()
        print(f"[{self.num_timesteps} steps {m:.1f} min] {r}", flush=True)
        score = r["mean_gates"] + r["finish_rate"] * (10 - (0 if np.isnan(r["lap_time"]) else r["lap_time"]))
        if score > self.best:
            self.best = score
            self.model.save(self.out / "best_model")

    def _on_training_end(self):
        self.evaluate()
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["ctbr", "srt"], default="ctbr")
    ap.add_argument("--steps", type=int, default=60_000_000)
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--eval-freq", type=int, default=2_000_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    env = RaceVecEnv(a.n_envs, action=a.action, seed=a.seed, dr=a.dr)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=4096, n_epochs=10, learning_rate=lambda f: 5e-4 * (0.1 + 0.9 * f), gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=-1.6,
                                   activation_fn=torch.nn.Tanh),
                tensorboard_log=str(out / "tb"), seed=a.seed, device="cpu", verbose=0)
    (out / "config.json").write_text(json.dumps(dict(vars(a), algo="ppo", task="race"), indent=1))
    cb = Cb(out, a.eval_freq, a.action)
    model.learn(a.steps, callback=cb)
    model.save(out / "final_model")


if __name__ == "__main__":
    main()
