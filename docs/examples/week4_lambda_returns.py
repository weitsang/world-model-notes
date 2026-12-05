"""Lambda-returns as critic targets, and symlog / two-hot targets for values of any scale.

Runnable: python week4_lambda_returns.py   (needs only NumPy)
Part 1 imagines many 15-step trajectories with noisy rewards and an imperfect critic, and
measures how far the lambda-return target at the first step is from the true value.
Part 2 shows why regressing raw returns is fragile when returns differ in scale.
"""
import numpy as np

rng = np.random.default_rng(0)
H, gamma, trials = 15, 0.99, 20000


def lambda_returns(rewards, values, lam):
    """rewards[0..H-1], values[0..H]; returns targets for steps 0..H-1."""
    out = np.zeros_like(rewards)
    nxt = values[..., -1]                                 # bootstrap from the critic at step H
    for t in reversed(range(rewards.shape[-1])):
        nxt = rewards[..., t] + gamma * ((1 - lam) * values[..., t + 1] + lam * nxt)
        out[..., t] = nxt
    return out


# True model: expected reward 1 per step, so the true value of a state with k steps
# to the end of a long episode is about sum_j gamma^j = (1 - gamma^k) / (1 - gamma).
k_left = 200 - np.arange(H + 1)
true_v = (1 - gamma ** k_left) / (1 - gamma)
rewards = 1.0 + rng.normal(0, 1.0, (trials, H))           # noisy imagined rewards
critic = true_v + 2.0 + rng.normal(0, 3.0, (trials, H + 1))   # critic: biased by +2, noisy

print("1. Error of the target for step 0 (true value %.1f)" % true_v[0])
print("   lambda |   bias | std dev |  RMSE")
for lam in (0.0, 0.5, 0.8, 0.95, 1.0):
    err = lambda_returns(rewards, critic, lam)[:, 0] - true_v[0]
    print(f"   {lam:6.2f} | {err.mean():6.2f} | {err.std():7.2f} | {np.sqrt((err**2).mean()):5.2f}")


def symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def symexp(x):
    return np.sign(x) * np.expm1(np.abs(x))


print("\n2. Gradient of a squared-error loss when the prediction is 10% too low")
for target in (1.0, 100.0, 10000.0):
    pred = 0.9 * target
    raw_grad = 2 * (pred - target)
    sym_grad = 2 * (symlog(pred) - symlog(target))         # regress in symlog space
    print(f"   target {target:8.0f}: raw gradient {raw_grad:9.1f}, symlog gradient {sym_grad:6.3f}")

bins = symexp(np.linspace(-20, 20, 255))                  # exponentially spaced bins
value = 7.3
i = np.searchsorted(bins, value)                          # bins[i-1] <= value < bins[i]
w = (bins[i] - value) / (bins[i] - bins[i - 1])
print(f"\n3. Two-hot target for {value}: weight {w:.3f} on bin {bins[i-1]:.3f}, "
      f"weight {1 - w:.3f} on bin {bins[i]:.3f}")
print(f"   expected value of the two-hot target: {w * bins[i-1] + (1 - w) * bins[i]:.3f}")
