"""An ensemble of learned dynamics models, compounding error, and planning with CEM.

Runnable: python week3_ensemble_mpc.py   (needs only NumPy)
The system is a damped pendulum-like point: angle x, velocity v, torque u in [-1, 1].
Each ensemble member is a least-squares model of the state change, fitted to its own
bootstrap resample of 300 random transitions collected with |x| < 1.
"""
import numpy as np

DT = 0.1
rng = np.random.default_rng(0)


def true_step(s, u):
    x, v = s[..., 0], s[..., 1]
    acc = u - 0.3 * v - 2.0 * np.sin(x)
    return np.stack([x + DT * v, v + DT * acc], axis=-1)


def features(s, u):                                   # cubic polynomial features
    x, v = s[..., 0], s[..., 1]
    u = np.broadcast_to(u, x.shape)
    cols = [np.ones_like(x), x, v, u, x * v, x * u, v * u, x**2, v**2, u**2, x**3, v**3]
    return np.stack(cols, axis=-1)


# ---- data from random torques near the bottom of the swing ----
S = np.column_stack([rng.uniform(-1, 1, 300), rng.uniform(-1, 1, 300)])
U = rng.uniform(-1, 1, 300)
D = true_step(S, U) - S + rng.normal(0, 0.01, (300, 2))    # observed state changes

E = 5
W = []
for _ in range(E):                                    # bootstrap: resample the data per member
    idx = rng.integers(0, 300, 300)
    W.append(np.linalg.lstsq(features(S[idx], U[idx]), D[idx], rcond=None)[0])


def model_step(s, u, member):
    return s + features(s, u) @ W[member]


print("1. Disagreement between ensemble members (std of predicted next velocity)")
for x in (0.5, 1.5, 3.0):
    preds = [model_step(np.array([x, 0.0]), 0.0, m)[1] for m in range(E)]
    print(f"   angle {x:3.1f} ({'inside' if x < 1 else 'outside'} the data): {np.std(preds):.5f}")

print("\n2. Open-loop error of one member: mean |angle error| over 100 starts inside the data")
s_true = np.column_stack([rng.uniform(-0.8, 0.8, 100), rng.uniform(-0.8, 0.8, 100)])
s_model = s_true.copy()
for h in range(1, 61):
    s_true, s_model = true_step(s_true, 0.0), model_step(s_model, 0.0, 0)
    if h in (1, 5, 20, 60):
        print(f"   {h:2d} steps: {np.abs(s_true[:, 0] - s_model[:, 0]).mean():.4f} rad")


def cem_plan(s, H=15, n=300, elites=30, iters=5):
    mean, std = np.zeros(H), np.ones(H)
    for _ in range(iters):
        U_seq = np.clip(mean + std * rng.standard_normal((n, H)), -1, 1)
        cost = np.zeros(n)
        for m in range(E):                            # average the cost over the ensemble
            st = np.repeat(s[None], n, axis=0)
            for h in range(H):
                st = model_step(st, U_seq[:, h], m)
                cost += ((st[:, 0] - 0.4) ** 2 + 0.01 * U_seq[:, h] ** 2) / E
        best = U_seq[np.argsort(cost)[:elites]]
        mean, std = best.mean(0), best.std(0) + 1e-3
    return mean[0]                                    # execute the first action only


print("\n3. MPC with CEM on the learned ensemble: hold the angle at 0.4 rad")
s = np.array([0.0, 0.0])
for t in range(1, 51):
    s = true_step(s, cem_plan(s))                     # act in the true system, then replan
    if t in (10, 20, 50):
        print(f"   step {t:2d}: angle = {s[0]:.3f}, velocity = {s[1]:.3f}")
