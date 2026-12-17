"""Rapid Motor Adaptation (Kumar et al., RSS 2021) for the quadrotor.

Phase 1 (``scripts/train.py --rma --obs priv``): PPO trains a base policy pi(s, z) where
z = mu(e) is a low-dimensional "extrinsics" latent encoded from the privileged parameters e
(mass, inertia, motor gains, lag, delay, true disturbance). mu is trained end-to-end with the policy.

Phase 2 (``scripts/train_adaptation.py``): freeze pi and mu; train an adaptation module
phi(history of states and actions) -> z_hat by regressing z = mu(e) on data collected with the
student itself in the loop. At deployment only the history is needed (no privileged info).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from .env import BASE_DIM, PRIV_DIM

Z_DIM = 8
HIST_FEAT = 19


class RMAExtractor(BaseFeaturesExtractor):
    """obs = [base | privileged] -> [base | z], z = mu(privileged)."""

    def __init__(self, observation_space: gym.spaces.Box, z_dim: int = Z_DIM, bounded: bool = False):
        super().__init__(observation_space, features_dim=BASE_DIM + z_dim)
        layers = [nn.Linear(PRIV_DIM, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, z_dim)]
        if bounded:
            layers.append(nn.Tanh())
        self.encoder = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        base, priv = obs[:, :BASE_DIM], obs[:, BASE_DIM:BASE_DIM + PRIV_DIM]
        return torch.cat([base, self.encoder(priv)], dim=1)


class AdaptationModule(nn.Module):
    """History (H x 19: v, R, omega, last action; newest first) -> z_hat."""

    def __init__(self, hist_len: int, z_dim: int = Z_DIM):
        super().__init__()
        self.hist_len = hist_len
        self.conv = nn.Sequential(
            nn.Conv1d(HIST_FEAT, 32, 5), nn.ELU(),
            nn.Conv1d(32, 32, 5, stride=2), nn.ELU())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, HIST_FEAT, hist_len)).numel()
        self.head = nn.Sequential(nn.Linear(n, 128), nn.ELU(), nn.Linear(128, z_dim))

    def forward(self, hist_flat: torch.Tensor) -> torch.Tensor:
        h = hist_flat.view(-1, self.hist_len, HIST_FEAT).transpose(1, 2)
        return self.head(self.conv(h).flatten(1))


def split_hist_priv(obs: torch.Tensor, hist_len: int):
    base = obs[:, :BASE_DIM]
    priv = obs[:, BASE_DIM:BASE_DIM + PRIV_DIM]
    hist = obs[:, BASE_DIM + PRIV_DIM:BASE_DIM + PRIV_DIM + HIST_FEAT * hist_len]
    return base, priv, hist


class Student:
    """Deployable RMA policy: frozen PPO policy head + adaptation module. Takes "hist_priv" obs but
    never reads the privileged block (it is only there so one env layout serves teacher targets too)."""

    def __init__(self, teacher, adapt: AdaptationModule):
        self.policy = teacher.policy
        self.adapt = adapt
        self.hist_len = adapt.hist_len

    @torch.no_grad()
    def features(self, obs: torch.Tensor) -> torch.Tensor:
        base, _, hist = split_hist_priv(obs, self.hist_len)
        return torch.cat([base, self.adapt(hist)], dim=1)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.policy.device)
        f = self.features(o)
        latent_pi = self.policy.mlp_extractor.forward_actor(f)
        mean = self.policy.action_net(latent_pi)
        return np.clip(mean.cpu().numpy(), -1, 1)

    @torch.no_grad()
    def teacher_z(self, obs: torch.Tensor) -> torch.Tensor:
        _, priv, _ = split_hist_priv(obs, self.hist_len)
        fe = getattr(self.policy, "pi_features_extractor", None) or self.policy.features_extractor
        return fe.encoder(priv)


def teacher_act_from_hist_priv(teacher, hist_len: int):
    """Teacher evaluated in a hist_priv env (drops the history block)."""
    def act(obs):
        o = obs[:, :BASE_DIM + PRIV_DIM]
        a, _ = teacher.predict(o, deterministic=True)
        return a
    return act
