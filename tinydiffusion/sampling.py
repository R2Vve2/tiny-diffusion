"""Reverse process: DDPM ancestral sampling and DDIM, both with classifier-free guidance.

Classifier-free guidance (Ho & Salimans, 2022): the same network is trained with the
class label randomly dropped, so it predicts both eps(x, t, y) and eps(x, t, null).
At sampling time we extrapolate away from the unconditional prediction:
    eps = eps_uncond + w * (eps_cond - eps_uncond)
w = 1 is plain conditional sampling; w > 1 trades diversity for class fidelity.
"""

from __future__ import annotations

import torch

from .schedule import NoiseSchedule


def guided_eps(model, x, t, y, guidance: float):
    if y is None or guidance == 1.0:
        return model(x, t, y)
    null = torch.full_like(y, model.num_classes)
    eps = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
    cond, uncond = eps.chunk(2)
    return uncond + guidance * (cond - uncond)


def clipped_x0_and_eps(x, eps, abar: float):
    """Estimate x0 from (x_t, eps), clip it to the data range, then re-derive eps from the
    clipped x0 so the pair stays consistent: sqrt(abar)*x0 + sqrt(1-abar)*eps == x_t.

    Without the re-derivation, DDIM moves along the *unclipped* eps. With strong guidance
    (w=3) eps is extrapolated far outside the training distribution, x0 and eps disagree,
    and the samples turn into saturated scribbles."""
    x0 = ((x - (1 - abar) ** 0.5 * eps) / abar ** 0.5).clamp(-1, 1)
    eps = (x - abar ** 0.5 * x0) / (1 - abar) ** 0.5
    return x0, eps


@torch.no_grad()
def ddpm_sample(model, sched: NoiseSchedule, shape, y=None, guidance: float = 1.0,
                generator: torch.Generator | None = None, device="cpu") -> torch.Tensor:
    """T denoising steps, each adding fresh noise (stochastic)."""
    model.eval()
    x = torch.randn(shape, generator=generator, device=device)
    for i in reversed(range(sched.T)):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = guided_eps(model, x, t, y, guidance)
        x0 = sched.predict_x0(x, t, eps).clamp(-1, 1)
        a_prev, a = sched.abar_prev[i].item(), sched.abar[i].item()
        beta = sched.betas[i].item()
        # mean of q(x_{t-1} | x_t, x0)
        mean = (a_prev ** 0.5 * beta / (1 - a)) * x0 + ((1 - beta) ** 0.5 * (1 - a_prev) / (1 - a)) * x
        if i > 0:
            noise = torch.randn(shape, generator=generator, device=device)
            x = mean + sched.posterior_var[i].item() ** 0.5 * noise
        else:
            x = mean
    return x


@torch.no_grad()
def ddim_sample(model, sched: NoiseSchedule, shape, steps: int = 50, eta: float = 0.0, y=None,
                guidance: float = 1.0, generator: torch.Generator | None = None, device="cpu",
                x_T: torch.Tensor | None = None) -> torch.Tensor:
    """DDIM (Song et al., 2021): skip timesteps. eta=0 is deterministic, so the same starting
    noise always gives the same image (useful for interpolation and reproducibility)."""
    model.eval()
    x = torch.randn(shape, generator=generator, device=device) if x_T is None else x_T.clone()
    ts = torch.linspace(sched.T - 1, 0, steps).round().long().tolist()
    for idx, i in enumerate(ts):
        t = torch.full((shape[0],), i, device=device, dtype=torch.long)
        eps = guided_eps(model, x, t, y, guidance)
        a = sched.abar[i].item()
        x0, eps = clipped_x0_and_eps(x, eps, a)
        a_prev = sched.abar[ts[idx + 1]].item() if idx + 1 < len(ts) else 1.0
        sigma = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)) ** 0.5
        dir_xt = (1 - a_prev - sigma ** 2) ** 0.5 * eps
        noise = torch.randn(shape, generator=generator, device=device) if eta > 0 else 0.0
        x = a_prev ** 0.5 * x0 + dir_xt + sigma * noise
    return x
