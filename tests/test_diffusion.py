import pytest
import torch
from torch.utils.data import TensorDataset

from tinydiffusion.sampling import clipped_x0_and_eps, ddim_sample, ddpm_sample, guided_eps
from tinydiffusion.schedule import NoiseSchedule
from tinydiffusion.train import EMA, diffusion_loss, load_model, train
from tinydiffusion.unet import UNet, timestep_embedding


@pytest.mark.parametrize("kind", ["cosine", "linear"])
def test_schedule_is_monotonic_and_ends_in_noise(kind):
    s = NoiseSchedule(1000, kind)
    assert torch.all(s.abar[1:] < s.abar[:-1])
    assert s.abar[0] > 0.99 and s.abar[-1] < 1e-3
    assert torch.all(s.snr()[1:] < s.snr()[:-1])


def test_q_sample_statistics():
    s = NoiseSchedule(1000)
    x0 = torch.ones(20000, 1, 1, 1)
    t = torch.full((20000,), 500)
    xt = s.q_sample(x0, t)
    a = s.abar[500]
    assert xt.mean().item() == pytest.approx(a.sqrt().item(), abs=0.02)
    assert xt.var().item() == pytest.approx((1 - a).item(), abs=0.03)


def test_predict_x0_inverts_q_sample():
    s = NoiseSchedule(100)
    x0 = torch.randn(4, 1, 28, 28)
    t = torch.tensor([0, 10, 50, 99])
    noise = torch.randn_like(x0)
    xt = s.q_sample(x0, t, noise)
    assert torch.allclose(s.predict_x0(xt, t, noise), x0, atol=1e-3)


def test_unet_shapes_and_conditioning():
    torch.manual_seed(0)
    m = UNet(base=16).eval()
    for p in m.parameters():  # zero-init blocks make outputs label-independent; perturb them
        p.data += 0.01 * torch.randn_like(p)
    x = torch.randn(3, 1, 28, 28)
    t = torch.tensor([1, 500, 999])
    out_a = m(x, t, torch.tensor([1, 2, 3]))
    out_b = m(x, t, torch.tensor([4, 5, 6]))
    assert out_a.shape == x.shape
    assert not torch.allclose(out_a, out_b)
    assert m(x, t).shape == x.shape  # unconditional


def test_timestep_embedding_distinguishes_steps():
    e = timestep_embedding(torch.tensor([0, 1, 999]), 32)
    assert e.shape == (3, 32)
    assert not torch.allclose(e[0], e[1])


def test_guidance_one_equals_conditional():
    torch.manual_seed(0)
    m = UNet(base=16).eval()
    x, t, y = torch.randn(2, 1, 28, 28), torch.tensor([5, 5]), torch.tensor([3, 4])
    assert torch.allclose(guided_eps(m, x, t, y, 1.0), m(x, t, y))


def test_ema_moves_toward_model():
    m = torch.nn.Linear(2, 2)
    ema = EMA(m, decay=0.5, warmup=False)
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    assert torch.allclose(ema.model.weight, m.weight - 0.5)


def test_ema_warmup_forgets_random_init():
    m = torch.nn.Linear(2, 2)
    ema = EMA(m, decay=0.999)
    assert ema.current_decay() == pytest.approx(0.1)  # first update keeps only 10% of the init
    with torch.no_grad():
        m.weight.add_(1.0)
    for _ in range(2000):
        ema.update(m)
    assert ema.current_decay() == pytest.approx(2001 / 2010)  # still ramping toward 0.999
    # without warmup ~13.5% of the initial weights would remain after 2,000 steps
    assert torch.allclose(ema.model.weight, m.weight, atol=1e-3)


def test_clipped_x0_and_eps_stay_consistent():
    # An extreme eps (as strong guidance produces) must not break x_t = sqrt(a)x0 + sqrt(1-a)eps.
    x = torch.randn(4, 1, 28, 28)
    eps = 20 * torch.randn_like(x)
    for a in (0.01, 0.5, 0.99):
        x0, e = clipped_x0_and_eps(x, eps, a)
        assert x0.min() >= -1 and x0.max() <= 1
        assert torch.allclose(a ** 0.5 * x0 + (1 - a) ** 0.5 * e, x, atol=1e-5)


def test_samplers_shapes_and_ddim_determinism():
    torch.manual_seed(0)
    m = UNet(base=16).eval()
    s = NoiseSchedule(50)
    y = torch.tensor([1, 2])
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    a = ddim_sample(m, s, (2, 1, 28, 28), steps=5, y=y, guidance=2.0, generator=g1)
    b = ddim_sample(m, s, (2, 1, 28, 28), steps=5, y=y, guidance=2.0, generator=g2)
    assert a.shape == (2, 1, 28, 28) and torch.equal(a, b)
    c = ddpm_sample(m, s, (2, 1, 28, 28), y=y)
    assert torch.isfinite(c).all()


def test_training_learns_to_denoise(tmp_path):
    # Tiny synthetic dataset: class 0 = horizontal bar, class 1 = vertical bar.
    x = -torch.ones(64, 1, 28, 28)
    y = torch.arange(64) % 2
    x[y == 0, :, 12:16, :] = 1
    x[y == 1, :, :, 12:16] = 1
    torch.manual_seed(0)
    m = UNet(base=16)
    s = NoiseSchedule(100)
    before = sum(diffusion_loss(m, s, x, y).item() for _ in range(5)) / 5
    meta = train(TensorDataset(x, y), tmp_path, epochs=30, batch_size=16, lr=2e-3, base=16, T=100,
                 device="cpu", ema_decay=0.9, log=lambda *_: None)
    model, sched = load_model(tmp_path / "ema.pt")
    model.train(False)
    torch.manual_seed(1)
    after = sum(diffusion_loss(model, sched, x, y).item() for _ in range(5)) / 5
    assert meta["loss_history"][-1] < meta["loss_history"][0]
    assert after < before * 0.6
