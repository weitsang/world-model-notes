# Week 2: Probabilistic Foundations: Latent Variable and State-Space Models

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Derive the ELBO and explain the reparameterisation trick.
- Write the Kalman filter predict and update equations and relate them to a learned latent dynamics model.
- Explain why the RSSM combines deterministic and stochastic state paths.


## Scope and prerequisites

Gaussian distributions, KL divergence, Bayes' rule, maximum likelihood and matrix multiplication.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 25 min | Latent variable models: VAEs, the ELBO and reparameterisation |
| 25 min | Linear-Gaussian state-space models and the Kalman filter |
| 15 min | Deep state-space models: Deep Kalman Filters |
| 25 min | The RSSM in PlaNet: prior, posterior and deterministic state |


## Latent variable models: VAEs, the ELBO and reparameterisation

*To be written.*

## Linear-Gaussian state-space models and the Kalman filter

*To be written.*

## Deep state-space models: Deep Kalman Filters

*To be written.*

## The RSSM in PlaNet: prior, posterior and deterministic state

*To be written.*

## Key equation

A linear-Gaussian state-space model has

\[
    \mathbf{z}_{t+1} = A\mathbf{z}_t + B\mathbf{a}_t + \mathbf{w}_t, \quad
    \mathbf{w}_t \sim \mathcal{N}(\mathbf{0}, Q),
\qquad
    \mathbf{x}_t = C\mathbf{z}_t + \mathbf{v}_t, \quad
    \mathbf{v}_t \sim \mathcal{N}(\mathbf{0}, R).
\]

The RSSM replaces the linear maps with neural networks and splits the state into a deterministic
part \(h_t\) and a stochastic part \(z_t\):

\[
    h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1}), \qquad
    z_t \sim p_\theta(z_t \mid h_t), \qquad
    z_t \sim q_\phi(z_t \mid h_t, x_t).
\]


## Code sketch

```python
import numpy as np

def kalman_step(mu, P, x, A, C, Q, R):
    # Predict
    mu_pred = A @ mu
    P_pred = A @ P @ A.T + Q
    # Update
    S = C @ P_pred @ C.T + R
    K = P_pred @ C.T @ np.linalg.inv(S)
    mu_new = mu_pred + K @ (x - C @ mu_pred)
    P_new = (np.eye(len(mu)) - K @ C) @ P_pred
    return mu_new, P_new
```


## Open source tools

- [PyTorch](https://github.com/pytorch/pytorch): worked example in the notes: a small VAE on CarRacing frames.
- [PlaNet reference code](https://github.com/google-research/planet): for reading, not necessarily running.


## Summary

*To be written.*


## Check your understanding

??? question "Why is the reparameterisation trick needed?"
    Sampling is not differentiable with respect to its parameters. Writing \(z = \mu + \sigma\epsilon\) moves the randomness into \(\epsilon\), so gradients flow to \(\mu\) and \(\sigma\).

??? question "Why does the RSSM need both a deterministic and a stochastic path?"
    The deterministic path carries information reliably over many steps; the stochastic path represents uncertainty and multiple possible futures.


## Further reading

- [Kingma and Welling (2013), *Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114)
- [Krishnan, Shalit and Sontag (2015), *Deep Kalman Filters*](https://arxiv.org/abs/1511.05121)
- [Hafner et al. (2018), *Learning Latent Dynamics for Planning from Pixels* (PlaNet)](https://arxiv.org/abs/1811.04551)
