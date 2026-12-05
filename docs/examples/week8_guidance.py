"""Week 8: classifier-free guidance and the counterfactual test, in one dimension.

Runnable: python week8_guidance.py   (needs only NumPy)

A toy "video model" predicts where a ball ends up after an action c, which is
"push left" or "push right". In the training data the action has a real but
weak effect: after "push right" the ball ends near +2 in 70% of clips and near
-2 in 30% (it was blocked, or the push was too weak), and the reverse after
"push left". Each end position has standard deviation 0.3.

For this data the best conditional and unconditional noise predictors can be
written exactly, so no network is trained. The program samples with
classifier-free guidance at several weights w and measures
  - action following: the fraction of samples on the side of the push,
  - the counterfactual test: from the same starting noise, how often the two
    actions lead to different outcomes,
  - the spread of the samples around the mode on the side of the push.
"""
import numpy as np

rng = np.random.default_rng(0)
MODES, SD = np.array([-2.0, 2.0]), 0.3
WEIGHTS = {"left": np.array([0.7, 0.3]), "right": np.array([0.3, 0.7]),
           None: np.array([0.5, 0.5])}           # None = condition dropped
N = 1000
beta = np.linspace(1e-4, 0.02, N)
alpha_bar = np.cumprod(1 - beta)


def eps_hat(x, n, c):
    """Exact E[noise | x_n, c]; c=None gives the unconditional predictor."""
    ab = alpha_bar[n]
    means, var = np.sqrt(ab) * MODES, ab * SD**2 + (1 - ab)
    logw = np.log(WEIGHTS[c]) - 0.5 * (x[:, None] - means) ** 2 / var
    w = np.exp(logw - logw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    score = (w * (means - x[:, None]) / var).sum(1)
    return -np.sqrt(1 - ab) * score


def sample(c, w, noise, steps=50):
    """Deterministic sampler with classifier-free guidance of weight w."""
    ns = np.linspace(N - 1, 0, steps).round().astype(int)
    x = noise.copy()
    for i, n in enumerate(ns):
        e_unc = eps_hat(x, n, None)
        e = e_unc + w * (eps_hat(x, n, c) - e_unc)
        x0 = (x - np.sqrt(1 - alpha_bar[n]) * e) / np.sqrt(alpha_bar[n])
        ab_next = alpha_bar[ns[i + 1]] if i + 1 < len(ns) else 1.0
        x = np.sqrt(ab_next) * x0 + np.sqrt(1 - ab_next) * e
    return x


noise = rng.standard_normal(4000)       # the same starting noise for both actions
print("guidance w | follows 'right' | outcome differs between actions | spread | mean of the 'right' mode")
for w in (0.0, 1.0, 3.0, 7.0):
    right, left = sample("right", w, noise), sample("left", w, noise)
    follows = np.mean(right > 0)
    differs = np.mean(np.sign(right) != np.sign(left))
    spread, centre = right[right > 0].std(), right[right > 0].mean()
    print(f"   {w:4.1f}    |      {follows:5.1%}      |             {differs:5.1%}"
          f"              |  {spread:.2f}  |  {centre:.2f}")
