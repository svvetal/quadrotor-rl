"""Collect flight data under many wind conditions and meta-learn the Neural-Fly basis Phi(x).

    python scripts/train_neuralfly.py          # writes results/neuralfly/basis.pt and training log
"""
import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from quadrl.controllers import L1Adaptive  # noqa: E402
from quadrl.dynamics import G, NOM  # noqa: E402
from quadrl.env import DR_WIND, EnvConfig, QuadVecEnv  # noqa: E402
from quadrl.neuralfly import Basis, features_np  # noqa: E402


def collect(n, steps, seed):
    env = QuadVecEnv(n, EnvConfig(dr=False, wind=DR_WIND, episode_s=steps * NOM.dt + 1, auto_reset=False,
                                  init_pos=0.1, init_tilt_deg=5), seed=seed)
    env.reset()
    ctl = L1Adaptive(n)
    X, Y, alive = [], [], np.ones(n, bool)
    for _ in range(steps):
        p_d, v_d, a_d = env.traj.eval(env.t)
        u = ctl(env.quad, p_d, v_d, a_d)
        T = np.clip(u, 0, NOM.umax).sum(1)
        v0, R0 = env.quad.v.copy(), env.quad.R.copy()
        _, _, done, _ = env.step_thrust(u)
        alive &= ~done
        y = (env.quad.v - v0) / NOM.dt - (np.array([0, 0, -G]) + (T / NOM.m)[:, None] * R0[:, :, 2])
        X.append(features_np(v0, R0, T))
        Y.append(y)
    X, Y = np.stack(X, 1), np.stack(Y, 1)  # (n, steps, .)
    return X[alive], Y[alive]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--h", type=int, default=6)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--ridge", type=float, default=0.1)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "neuralfly")
    a = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    X, Y = collect(a.conditions, a.steps, 0)
    print(f"collected {X.shape[0]} conditions x {X.shape[1]} steps in {time.time() - t0:.0f}s", flush=True)
    X, Y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    ntr = int(0.85 * len(X))
    Xtr, Ytr, Xva, Yva = X[:ntr], Y[:ntr], X[ntr:], Y[ntr:]
    basis = Basis(a.h)
    opt = torch.optim.Adam(basis.parameters(), lr=1e-3)

    def meta_loss(xb, yb, win=100):
        # adaptation window and query window drawn from nearby times in the same condition
        T = xb.shape[1]
        s = np.random.randint(0, T - 2 * win)
        xa, ya, xq, yq = xb[:, s:s + win], yb[:, s:s + win], xb[:, s + win:s + 2 * win], yb[:, s + win:s + 2 * win]
        pa = basis(xa)  # (B, win, k)
        k = pa.shape[-1]
        A = pa.transpose(1, 2) @ pa + a.ridge * torch.eye(k)
        coef = torch.linalg.solve(A, pa.transpose(1, 2) @ ya)  # (B, k, 3)
        return torch.mean((basis(xq) @ coef - yq) ** 2)

    def const_only_loss(xb, yb, win=100):
        """Baseline: adapt only a constant (what integral/L1 effectively do)."""
        T = xb.shape[1]
        s = 200
        return torch.mean((yb[:, s + win:s + 2 * win] - yb[:, s:s + win].mean(1, keepdim=True)) ** 2).item()

    log = []
    for it in range(1, a.iters + 1):
        idx = torch.randint(0, ntr, (64,))
        loss = meta_loss(Xtr[idx], Ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 250 == 0:
            with torch.no_grad():
                np.random.seed(1)
                va = float(np.mean([meta_loss(Xva, Yva).item() for _ in range(10)]))
            log.append(dict(iter=it, train=loss.item(), val=va))
            print(f"iter {it} train {loss.item():.4f} val {va:.4f}", flush=True)
    base = const_only_loss(Xva, Yva)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"h": a.h, "state": basis.state_dict()}, a.out / "basis.pt")
    (a.out / "train_log.json").write_text(json.dumps(dict(log=log, const_only_val_mse=base,
                                                          noise_floor_mse=NOM.sigma_t ** 2), indent=1))
    print(f"val MSE learned basis {log[-1]['val']:.4f} vs constant-only {base:.4f} (noise floor ~{NOM.sigma_t**2:.4f})")


if __name__ == "__main__":
    main()
