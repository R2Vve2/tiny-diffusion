"""Training: epsilon-prediction MSE loss, label dropout for CFG, EMA weights, AdamW."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .schedule import NoiseSchedule
from .unet import UNet


class EMA:
    """Exponential moving average of weights. Sampling with the EMA copy gives visibly
    cleaner images than the raw weights, which jitter from step to step.

    Warmup matters: the copy starts from the *random* initial weights, and with a fixed
    decay of 0.999 they would still make up 0.999^n of the average after n steps (15% after
    1,900 steps), which shows up as noise in the samples. The effective decay therefore
    ramps up as min(decay, (1 + n) / (10 + n))."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999, warmup: bool = True):
        self.decay, self.warmup, self.updates = decay, warmup, 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + self.updates) / (10 + self.updates))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.current_decay()
        self.updates += 1
        for e, p in zip(self.model.parameters(), model.parameters(), strict=True):
            e.lerp_(p, 1 - d)
        for e, b in zip(self.model.buffers(), model.buffers(), strict=True):
            e.copy_(b)


def diffusion_loss(model, sched: NoiseSchedule, x0, y, p_uncond: float = 0.1):
    t = torch.randint(0, sched.T, (x0.size(0),), device=x0.device)
    noise = torch.randn_like(x0)
    xt = sched.q_sample(x0, t, noise)
    if y is not None and p_uncond > 0:
        drop = torch.rand(y.shape, device=y.device) < p_uncond
        y = torch.where(drop, torch.full_like(y, model.num_classes), y)
    return F.mse_loss(model(xt, t, y), noise)


def load_dataset(name: str = "mnist", root: str = "data") -> TensorDataset:
    from torchvision import datasets

    cls = {"mnist": datasets.MNIST, "fashion": datasets.FashionMNIST}[name]
    ds = cls(root, train=True, download=True)
    x = ds.data.float().div(255).mul(2).sub(1).unsqueeze(1)  # [0,255] -> [-1, 1]
    return TensorDataset(x, ds.targets.long())


def train(dataset: TensorDataset, out_dir: str | Path, epochs: int = 10, batch_size: int = 128,
          lr: float = 2e-4, base: int = 32, T: int = 1000, device: str | None = None,
          max_steps: int | None = None, seed: int = 0, ema_decay: float = 0.999, log=print) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sched = NoiseSchedule(T)
    model = UNet(base=base).to(device)
    ema = EMA(model, ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    log(f"UNet: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params | {len(dataset)} images "
        f"| device {device}")
    step, losses, t0 = 0, [], time.time()
    for epoch in range(epochs):
        running, n_batches = 0.0, 0
        for x, y in loader:
            loss = diffusion_loss(model, sched, x.to(device), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            running += loss.item()
            n_batches += 1
            step += 1
            if max_steps and step >= max_steps:
                break
        losses.append(running / max(1, n_batches))
        log(f"epoch {epoch + 1}/{epochs} | loss {losses[-1]:.4f} | {time.time() - t0:.0f}s")
        torch.save({"model": ema.model.state_dict(), "base": base, "T": T}, out / "ema.pt")
        if max_steps and step >= max_steps:
            break
    meta = {"epochs_done": len(losses), "steps": step, "loss_history": losses,
            "seconds": round(time.time() - t0, 1)}
    (out / "train_log.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_model(path: str | Path, device: str = "cpu") -> tuple[UNet, NoiseSchedule]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = UNet(base=ckpt["base"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), NoiseSchedule(ckpt["T"])
