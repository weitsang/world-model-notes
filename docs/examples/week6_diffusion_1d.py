"""Denoising diffusion on one-dimensional data with two modes, using the exact noise predictor.

Runnable: python week6_diffusion_1d.py   (needs only NumPy)
Data: half the samples near -2 and half near +2 (standard deviation 0.3). For such data the
best possible noise predictor can be written down exactly, so no network is trained; the
program shows what the forward process does, what a sampler produces with different numbers
of denoising steps, and why a single regression to the mean gives an average, not a sample.
"""
import numpy as np

rng = np.random.default_rng(0)
MODES, SD = np.array([-2.0, 2.0]), 0.3
N = 1000
beta = np.linspace(1e-4, 0.02, N)                     # linear noise schedule, steps 1..N
alpha_bar = np.cumprod(1 - beta)


def eps_hat(x, n):
    """Exact E[noise | x at step n] for the two-mode data (n is 0-based here)."""
    ab = alpha_bar[n]
    means, var = np.sqrt(ab) * MODES, ab * SD**2 + (1 - ab)
    logw = -0.5 * (x[:, None] - means) ** 2 / var
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    score = (w * (means - x[:, None]) / var).sum(1)   # gradient of log density at x
    return -np.sqrt(1 - ab) * score


def sample(steps, count=4000):
    """Deterministic (DDIM-style) sampler that visits `steps` evenly spaced noise levels."""
    ns = np.linspace(N - 1, 0, steps).round().astype(int)
    x = rng.standard_normal(count)
    for i, n in enumerate(ns):
        e = eps_hat(x, n)
        x0 = (x - np.sqrt(1 - alpha_bar[n]) * e) / np.sqrt(alpha_bar[n])
        ab_next = alpha_bar[ns[i + 1]] if i + 1 < len(ns) else 1.0
        x = np.sqrt(ab_next) * x0 + np.sqrt(1 - ab_next) * e
    return x


def describe(x):
    near = np.abs(np.abs(x) - 2) < 0.6
    return (f"{near.mean():5.1%} within 0.6 of a mode, {np.mean(x > 0):5.1%} positive, "
            f"spread of the positive samples {x[x > 0].std():.2f}")


print("1. Forward process: x_n = sqrt(alpha_bar) x_0 + sqrt(1 - alpha_bar) noise")
x0 = rng.choice(MODES, 4000) + SD * rng.standard_normal(4000)
for n in (0, 100, 300, 999):
    xn = np.sqrt(alpha_bar[n]) * x0 + np.sqrt(1 - alpha_bar[n]) * rng.standard_normal(4000)
    print(f"   step {n + 1:4d}: signal weight {np.sqrt(alpha_bar[n]):.3f}, "
          f"std of x_n {xn.std():.2f}")

print("\n2. Samples from pure noise with different numbers of denoising steps")
for steps in (1000, 50, 10, 2, 1):
    print(f"   {steps:4d} steps: {describe(sample(steps))}")

print("\n3. One regression step from pure noise to the expected clean value")
x = rng.standard_normal(4000)
x0_mean = (x - np.sqrt(1 - alpha_bar[-1]) * eps_hat(x, N - 1)) / np.sqrt(alpha_bar[-1])
print(f"   mean |x| = {np.abs(x0_mean).mean():.3f}: every output is close to 0, between the modes")
