"""Noise schedules and the forward (noising) process of DDPM.

Forward process: q(x_t | x_0) = N( sqrt(abar_t) * x_0, (1 - abar_t) * I )
so a noisy sample at any step t can be drawn in one shot:
    x_t = sqrt(abar_t) * x_0 + sqrt(1 - abar_t) * eps,   eps ~ N(0, I)
The network is trained to predict eps from (x_t, t).
"""

from __future__ import annotations

import math

import torch


def linear_betas(T: int, start: float = 1e-4, end: float = 0.02) -> torch.Tensor:
    return torch.linspace(start, end, T)


def cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal (2021): abar_t follows a squared cosine, which destroys information
    more evenly over time than the linear schedule (useful for small images)."""
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    abar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    abar = abar / abar[0]
    betas = 1 - abar[1:] / abar[:-1]
    return betas.clamp(max=0.999).float()


class NoiseSchedule:
    def __init__(self, T: int = 1000, kind: str = "cosine"):
        self.T = T
        self.kind = kind
        self.betas = cosine_betas(T) if kind == "cosine" else linear_betas(T)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)
        self.abar_prev = torch.cat([torch.ones(1), self.abar[:-1]])
        # variance of the true posterior q(x_{t-1} | x_t, x_0)
        self.posterior_var = self.betas * (1 - self.abar_prev) / (1 - self.abar)

    @staticmethod
    def _gather(v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return v.to(t.device)[t].view(-1, 1, 1, 1)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        noise = torch.randn_like(x0) if noise is None else noise
        a = self._gather(self.abar, t)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def predict_x0(self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        a = self._gather(self.abar, t)
        return (xt - (1 - a).sqrt() * eps) / a.sqrt()

    def snr(self) -> torch.Tensor:
        """Signal-to-noise ratio abar / (1 - abar); falls monotonically with t."""
        return self.abar / (1 - self.abar)
