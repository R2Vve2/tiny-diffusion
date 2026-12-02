# tiny-diffusion

[![CI](https://github.com/R2Vve2/tiny-diffusion/actions/workflows/ci.yml/badge.svg)](https://github.com/R2Vve2/tiny-diffusion/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License](https://img.shields.io/badge/license-MIT-green)

**A class-conditional diffusion model written from scratch in PyTorch: the same ideas as Stable Diffusion (noise schedules, a U-Net denoiser, DDPM and DDIM sampling, classifier-free guidance, EMA), small enough to train on a laptop CPU.** Ask for a digit and it draws a new one.

![samples](assets/samples.png)

*Each row is one requested digit (0-9), 8 samples per row, generated with 50 DDIM steps and guidance scale 3 by a 2.1M-parameter model trained for 5 epochs (66 minutes) on MNIST on a laptop CPU (no GPU). Not cherry-picked: this is the first grid from seed 0.*

## How it works

**Forward process.** Gaussian noise is added over T=1000 steps. Thanks to the closed form
`x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε`, any step can be sampled in one shot. The **cosine schedule** (Nichol & Dhariwal, 2021) destroys information evenly over time; the original linear schedule is included for comparison.

**Training objective.** Pick an image, a random step t and noise ε; the network predicts ε from `(x_t, t, class)`; loss = MSE. That is the whole objective.

**Denoiser: a small U-Net** (28 → 14 → 7 → 14 → 28 with skip connections):
- residual blocks with GroupNorm and SiLU; the last conv of each block is zero-initialised so every block starts as the identity
- sinusoidal **timestep embedding** + learned **class embedding**, injected into every block as a FiLM scale and shift
- **self-attention** at the 7×7 bottleneck for global shape coherence

**EMA weights.** An exponential moving average of the weights (decay 0.999, with warmup) is what gets saved and sampled; it gives visibly cleaner samples than the raw, step-to-step noisy weights.

**Samplers.**
- `ddpm_sample`: the full 1000-step ancestral sampler with the true posterior variance
- `ddim_sample`: 50 steps instead of 1000, deterministic when η=0 (same starting noise → same image)

**Classifier-free guidance.** During training the label is dropped 10% of the time, so one network learns both `ε(x, t, y)` and `ε(x, t, ∅)`. At sampling time, `ε = ε_∅ + w·(ε_y − ε_∅)`: `w = 1` is plain conditional sampling, `w > 1` trades diversity for class fidelity. This is the "CFG scale" of Stable Diffusion. Both predictions are computed in one doubled batch.

## Quickstart

```bash
pip install -e ".[dev]"
python -m tinydiffusion sample --ckpt checkpoints/mnist_ema.pt --classes 3,3,3 --per-class 8 --guidance 3 --out threes.png   # trained model included (8 MB)
python -m tinydiffusion train --dataset mnist --epochs 5            # or --dataset fashion
python -m tinydiffusion sample --ckpt runs/mnist/ema.pt --classes 7,7,7 --per-class 8 --guidance 3 --out sevens.png
python -m tinydiffusion sample --sampler ddpm --guidance 1 --out ddpm.png
```

On a GPU, train for 20-30 epochs (`--epochs 30 --base 64`) for sharper, more varied samples; it uses CUDA automatically.

## Training run

Command: `python -m tinydiffusion train --dataset mnist --epochs 5 --base 32` (seed 0, batch 128, AdamW lr 2e-4, laptop CPU).

| epoch | train loss (ε-MSE) | elapsed |
|---|---|---|
| 1 | 0.1031 | 16 min |
| 2 | 0.0555 | 29 min |
| 3 | 0.0500 | 41 min |
| 4 | 0.0474 | 54 min |
| 5 | 0.0459 | 66 min |

2,340 optimizer steps, 2.08M parameters. Sampling 80 images with 50 DDIM steps and guidance takes about 30 seconds on the same CPU, including startup.

**Guidance scale 1 vs 3** (same seed): with `w = 1` most digits are right but some are malformed or drift toward another class; `w = 3` makes every row match its label.

![guidance 1](assets/samples_guidance1.png)

### Two bugs worth knowing about

1. **EMA without warmup.** The EMA copy starts from the random initial weights. With a fixed decay of 0.999, after the 1,872 steps of a first run those random weights still made up 0.999^1872 ≈ 15% of the saved model, and the samples were covered in noise. The fix is the standard warmup `decay = min(0.999, (1 + n) / (10 + n))`, with a test that the EMA matches the model after 2,000 steps.
2. **Clipping x̂₀ without re-deriving ε in DDIM.** DDIM clips the predicted clean image to [-1, 1] but then stepped along the *unclipped* noise prediction. That is harmless at `w = 1`, but at `w = 3` the guided ε is extrapolated far outside anything seen in training, x̂₀ and ε disagree, and every sample turned into a saturated scribble. Re-deriving `ε = (x_t − √ᾱ·x̂₀) / √(1−ᾱ)` from the clipped x̂₀ fixes it (`clipped_x0_and_eps`); `w = 5` is now clean too.

## Tests

`pytest -q`: 12 tests on the maths, not just shapes: both schedules decrease monotonically and end in pure noise, `q_sample` has the analytically correct mean and variance, `predict_x0` exactly inverts `q_sample`, the U-Net output depends on the class label, timestep embeddings differ across steps, guidance scale 1 equals conditional sampling, EMA moves by the right amount and its warmup forgets the random init, clipped x̂₀/ε pairs still reconstruct x_t exactly under extreme guidance, DDIM is deterministic, DDPM produces finite samples, and a short training run on a synthetic two-class dataset cuts the denoising loss substantially.

## Layout

```
tinydiffusion/schedule.py   linear + cosine schedules, q_sample, x0 prediction
tinydiffusion/unet.py       class-conditional U-Net (FiLM, self-attention)
tinydiffusion/sampling.py   DDPM, DDIM, classifier-free guidance
tinydiffusion/train.py      training loop, label dropout, EMA, checkpoints
tinydiffusion/cli.py        train | sample
checkpoints/mnist_ema.pt    the trained EMA weights behind the samples above
```

## References

Ho et al., *Denoising Diffusion Probabilistic Models* (2020) · Song et al., *Denoising Diffusion Implicit Models* (2021) · Nichol & Dhariwal, *Improved DDPM* (2021) · Ho & Salimans, *Classifier-Free Diffusion Guidance* (2022)

## License

MIT
