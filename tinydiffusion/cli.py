"""`python -m tinydiffusion train|sample|denoise-strip`"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from .sampling import ddim_sample, ddpm_sample
from .train import load_dataset, load_model, train


def main(argv=None):
    p = argparse.ArgumentParser(prog="tinydiffusion")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    t.add_argument("--out", default="runs/mnist")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--base", type=int, default=32)
    t.add_argument("--max-steps", type=int, default=None)

    s = sub.add_parser("sample")
    s.add_argument("--ckpt", default="runs/mnist/ema.pt")
    s.add_argument("--out", default="samples.png")
    s.add_argument("--classes", default="0,1,2,3,4,5,6,7,8,9", help="comma list, or 'none'")
    s.add_argument("--per-class", type=int, default=8)
    s.add_argument("--sampler", choices=["ddim", "ddpm"], default="ddim")
    s.add_argument("--steps", type=int, default=50)
    s.add_argument("--guidance", type=float, default=3.0)
    s.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    if a.cmd == "train":
        res = train(load_dataset(a.dataset), a.out, epochs=a.epochs, batch_size=a.batch_size, lr=a.lr,
                    base=a.base, max_steps=a.max_steps)
        print(f"done: final loss {res['loss_history'][-1]:.4f} -> {a.out}/ema.pt")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, sched = load_model(a.ckpt, device)
    g = torch.Generator(device=device).manual_seed(a.seed)
    if a.classes == "none":
        y, n = None, a.per_class * 10
    else:
        cls = [int(c) for c in a.classes.split(",")]
        y = torch.tensor([c for c in cls for _ in range(a.per_class)], device=device)
        n = len(y)
    shape = (n, 1, 28, 28)
    if a.sampler == "ddim":
        x = ddim_sample(model, sched, shape, steps=a.steps, y=y, guidance=a.guidance, generator=g,
                        device=device)
    else:
        x = ddpm_sample(model, sched, shape, y=y, guidance=a.guidance, generator=g, device=device)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_image((x + 1) / 2, a.out, nrow=a.per_class)
    print(f"saved {n} samples to {a.out}")


if __name__ == "__main__":
    main()
