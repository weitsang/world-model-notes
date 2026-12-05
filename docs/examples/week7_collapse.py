"""Week 7: embedding prediction, collapse, and what the embedding keeps.

Each observation x in R^8 mixes a predictable factor s in R^2 with a nuisance
n in R^6. Two views of the same moment share s (up to small noise) but have
independent nuisances, like two frames of a tree whose trunk moves predictably
while its leaves do not. The nuisance has three times the standard deviation
of s.

A linear encoder z = W x (2 dimensions) and a linear predictor P are trained so
that P z_context predicts the target embedding z_target. Three variants:

  no stop-gradient : the target is W x_target, and gradients flow into it
  stop-gradient    : the target is W x_target, treated as a constant
  stop-gradient+EMA: the target uses W_bar, a moving average of W

For comparison, PCA keeps the two directions of largest variance, which is
what a linear autoencoder trained to reconstruct x would keep.

Requires only NumPy.
"""
import numpy as np

D, K, d = 8, 2, 2          # observation size, predictable factors, embedding size
rng = np.random.default_rng(0)
A = np.linalg.qr(rng.normal(size=(D, D)))[0]   # fixed mixing (a rotation)


def views(batch):
    """Two views sharing s, with independent nuisances."""
    s = rng.normal(size=(batch, K))
    n_c = 3.0 * rng.normal(size=(batch, D - K))
    n_t = 3.0 * rng.normal(size=(batch, D - K))
    x_c = np.hstack([s, n_c]) @ A.T
    x_t = np.hstack([s + 0.1 * rng.normal(size=(batch, K)), n_t]) @ A.T
    return s, n_c, x_c, x_t


def probe_r2(z, y):
    """R^2 of a linear probe that predicts y from z."""
    X = np.hstack([z, np.ones((len(z), 1))])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((X @ coef - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()


def report(label, z, s, n):
    noisy = z + 0.01 * rng.normal(size=z.shape)   # any small downstream noise
    print(f"   {label:<18} spread {np.linalg.norm(z.std(0)):6.3f}   "
          f"R^2 for s {probe_r2(noisy, s):5.2f}   R^2 for nuisance {probe_r2(noisy, n):5.2f}")


def train(variant, steps=20000, lr=0.01, kappa=0.99, checkpoints=()):
    r = np.random.default_rng(1)
    W = 0.3 * r.normal(size=(d, D))
    P = np.eye(d) + 0.1 * r.normal(size=(d, d))
    W_bar = W.copy()
    for step in range(steps + 1):
        if step in checkpoints:
            s, n, x_c, _ = views(4000)
            report(f"step {step}", x_c @ W.T, s, n)
        if step == steps:
            break
        _, _, x_c, x_t = views(256)
        z_c = x_c @ W.T
        target_W = W_bar if variant == "stop-gradient+EMA" else W
        err = z_c @ P.T - x_t @ target_W.T            # predicted minus target embedding
        grad_P = 2 * err.T @ z_c / len(err)
        grad_W = 2 * (P.T @ err.T) @ x_c / len(err)   # through the context branch
        if variant == "no stop-gradient":
            grad_W -= 2 * err.T @ x_t / len(err)      # and through the target branch
        W -= lr * grad_W
        P -= lr * grad_P
        W_bar = kappa * W_bar + (1 - kappa) * W
    return W


print("1. Training the encoder and predictor (spread = size of the embeddings)")
for variant in ["no stop-gradient", "stop-gradient", "stop-gradient+EMA"]:
    print(f"  {variant}")
    train(variant, checkpoints=(0, 1000, 5000, 20000))

print("\n2. PCA: the two directions of largest variance")
s, n, x_c, _ = views(4000)
x0 = x_c - x_c.mean(0)
top2 = np.linalg.svd(x0, full_matrices=False)[2][:2]
report("PCA", x0 @ top2.T, s, n)
