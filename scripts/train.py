"""Train an end-to-end (rotor-thrust) quadrotor policy with PPO or SAC.

    python scripts/train.py --algo ppo --steps 30000000 --name ppo_nominal_s0
    python scripts/train.py --algo sac --steps 3000000  --name sac_nominal_s0
    python scripts/train.py --algo ppo --dr --wind random --obs priv --name ppo_teacher_s0   # Stage 3 teacher
    python scripts/train.py --algo ppo --steps 200000 --eval-freq 100000 --name smoke       # smoke test

Writes runs/<name>/: config.json, eval_log.csv (RMSE/crash vs env steps), TensorBoard logs,
best_model.zip (lowest eval score) and final_model.zip.
"""
import argparse
import csv
import dataclasses
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from quadrl.dynamics import WindConfig  # noqa: E402
from quadrl.env import DR_WIND, EnvConfig, QuadVecEnv  # noqa: E402
from quadrl.evaluate import make_eval_env, run, sb3_actor  # noqa: E402
from quadrl.rma import RMAExtractor  # noqa: E402


class EvalCallback(BaseCallback):
    """Every ``freq`` env steps: run the fixed eval scenarios, log, keep the best checkpoint."""

    def __init__(self, out: pathlib.Path, freq: int, scenarios, obs: str, hist_len: int, action: str):
        super().__init__()
        self.action = action
        self.out, self.freq, self.scenarios, self.obs, self.hist_len = out, freq, scenarios, obs, hist_len
        self.next = freq
        self.best = np.inf
        self.t0 = time.time()
        self.f = open(out / "eval_log.csv", "w", newline="")  # noqa: SIM115
        self.w = csv.writer(self.f)
        self.w.writerow(["steps", "minutes", "score"] + [f"{t}|{c}|{m}" for t, c in scenarios
                                                          for m in ("rmse", "crash")])
        self.ep_info = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.ep_info.append(info["episode"])
        if self.num_timesteps >= self.next:
            self.next += self.freq
            self.evaluate()
        return True

    def evaluate(self):
        act = sb3_actor(self.model)
        row, score = [], 0.0
        for task, cond in self.scenarios:
            r = run(make_eval_env(task, cond, obs=self.obs, hist_len=self.hist_len, episode_s=6.0,
                                  action=self.action), act)
            row += [round(r["rmse"], 4), round(r["crash_rate"], 3)]
            score += r["rmse"] + 1.0 * r["crash_rate"]
        score /= len(self.scenarios)
        mins = (time.time() - self.t0) / 60
        self.w.writerow([self.num_timesteps, round(mins, 1), round(score, 4)] + row)
        self.f.flush()
        if self.ep_info:
            crash = np.mean([e["crash"] for e in self.ep_info[-500:]])
            err = np.mean([e["mean_err"] for e in self.ep_info[-500:]])
            self.logger.record("train/ep_crash_rate", crash)
            self.logger.record("train/ep_mean_err", err)
        self.logger.record("eval/score", score)
        print(f"[{self.num_timesteps:>10d} steps, {mins:6.1f} min] eval score {score:.4f} {row}", flush=True)
        if score < self.best:
            self.best = score
            self.model.save(self.out / "best_model")

    def _on_training_end(self):
        self.evaluate()
        self.f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["ppo", "sac"], required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--obs", choices=["base", "priv", "hist", "l1", "hist_priv"], default="base")
    ap.add_argument("--hist-len", type=int, default=20)
    ap.add_argument("--action", choices=["srt", "ctbr"], default="srt", help="rotor thrusts or thrust + body rates")
    ap.add_argument("--dr", action="store_true", help="domain randomisation of physical parameters")
    ap.add_argument("--wind", choices=["none", "random", "course_const", "course_tv"], default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-freq", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-std-init", type=float, default=-1.6)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n-steps", type=int, default=64, help="PPO rollout length per env")
    ap.add_argument("--batch", type=int, default=4096, help="PPO minibatch")
    ap.add_argument("--epochs", type=int, default=10, help="PPO epochs per rollout")
    ap.add_argument("--sac-grad-steps", type=int, default=2, help="SAC gradient steps per vectorised env step")
    ap.add_argument("--sac-batch", type=int, default=512)
    ap.add_argument("--rma-bounded", action="store_true", help="tanh on the RMA latent")
    ap.add_argument("--no-ortho", action="store_true", help="disable SB3 orthogonal init")
    ap.add_argument("--rma", action="store_true", help="RMA phase 1: encode privileged obs into a latent z (needs --obs priv)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    ppo = a.algo == "ppo"
    steps = a.steps or (40_000_000 if ppo else 2_000_000)
    n_envs = a.n_envs or (256 if ppo else 16)
    eval_freq = a.eval_freq or (1_000_000 if ppo else 100_000)
    wind = DR_WIND if a.wind == "random" else WindConfig(kind=a.wind)
    cfg = EnvConfig(obs=a.obs, hist_len=a.hist_len, dr=a.dr, wind=wind, action=a.action)
    out = a.out / a.name
    out.mkdir(parents=True, exist_ok=True)
    env = QuadVecEnv(n_envs, cfg, seed=a.seed)

    scen = [("helix", "nominal"), ("figure8", "nominal"), ("random", "nominal")]
    if a.dr or a.wind != "none":
        scen += [("random", "dr_random"), ("helix", "course_tv_wind")]

    if ppo:
        device = "cpu" if a.device == "auto" else a.device
        pk = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]), log_std_init=a.log_std_init,
                  activation_fn=torch.nn.Tanh)
        if a.rma:
            assert a.obs == "priv", "--rma needs --obs priv"
            # separate encoders for actor and critic: with a shared encoder the large value loss
            # dominates the encoder's gradients and the policy did not learn
            pk.update(features_extractor_class=RMAExtractor, share_features_extractor=False,
                      features_extractor_kwargs=dict(bounded=a.rma_bounded))
            if a.no_ortho:
                pk.update(ortho_init=False)
        model = PPO("MlpPolicy", env, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs,
                    learning_rate=lambda f: a.lr * (0.1 + 0.9 * f),  # linear decay to 10%: late-run PPO oscillated
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=0.5,
                    policy_kwargs=pk, tensorboard_log=str(out / "tb"), seed=a.seed, device=device, verbose=0)
    else:
        device = a.device
        model = SAC("MlpPolicy", env, buffer_size=1_000_000, batch_size=a.sac_batch, learning_rate=3e-4,
                    learning_starts=20_000, train_freq=1, gradient_steps=a.sac_grad_steps, gamma=0.99, tau=0.005,
                    ent_coef="auto", target_entropy=-4.0,
                    policy_kwargs=dict(net_arch=[256, 256]),
                    tensorboard_log=str(out / "tb"), seed=a.seed, device=device, verbose=0)

    meta = dict(vars(a), steps=steps, n_envs=n_envs, eval_freq=eval_freq, env=dataclasses.asdict(cfg),
                device=str(model.device), scenarios=scen)
    meta["out"] = str(meta["out"])
    (out / "config.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"training {a.algo} for {steps} steps on {model.device}, {n_envs} envs, obs={a.obs} dr={a.dr} wind={a.wind}",
          flush=True)
    cb = EvalCallback(out, eval_freq, scen, a.obs, a.hist_len, a.action)
    model.learn(total_timesteps=steps, callback=cb, progress_bar=False)
    model.save(out / "final_model")
    print("done; best score", cb.best, flush=True)


if __name__ == "__main__":
    main()
