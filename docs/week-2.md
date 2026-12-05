# Week 2: Probabilistic Foundations: Latent Variable and State-Space Models

## Learning objectives

By the end of this week, you should be able to:

- Derive the ELBO and explain the reparameterisation trick.
- Write the Kalman filter predict and update equations and relate them to a learned latent dynamics model.
- Explain why the RSSM combines deterministic and stochastic state paths.


## Scope and prerequisites

Gaussian distributions, KL divergence, Bayes' rule, maximum likelihood and matrix multiplication.
Week 1's vocabulary of states, observations and actions.

!!! note "Quick refresher: KL divergence"
    For distributions \(q\) and \(p\),
    \(\mathrm{KL}(q \,\|\, p) = \mathbb{E}_{q}\!\left[\log q(z) - \log p(z)\right] \ge 0\), with
    equality only when \(q = p\). It is not symmetric. For two diagonal Gaussians it has a closed
    form, which is why Gaussian latents are so common.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 25 min | Latent variable models: VAEs, the ELBO and reparameterisation |
| 25 min | Linear-Gaussian state-space models and the Kalman filter |
| 15 min | Deep state-space models: Deep Kalman Filters |
| 25 min | The RSSM in PlaNet: prior, posterior and deterministic state |


## Latent variable models: VAEs, the ELBO and reparameterisation

In Week 1 the World Models agent compressed each \(96 \times 96 \times 3\) frame (27,648 numbers)
into a 32-dimensional vector before predicting anything. Predicting in a small latent space is
cheaper and easier than predicting raw pixels. This section explains how to learn such a
compression in a principled, probabilistic way.

### The generative story

A **latent variable model** assumes each observation \(x\) is generated from an unobserved latent
variable \(z\):

\[
    z \sim p(z) = \mathcal{N}(0, I), \qquad x \sim p_\theta(x \mid z).
\]

The **decoder** \(p_\theta(x \mid z)\) is a neural network, for example one that outputs the mean
of a Gaussian over pixels. To fit \(\theta\) by maximum likelihood we need the marginal likelihood

\[
    p_\theta(x) = \int p_\theta(x \mid z)\, p(z)\, dz,
\]

which is intractable: the integral is over a high-dimensional \(z\) and the decoder is a neural
network. The posterior \(p_\theta(z \mid x) = p_\theta(x \mid z)p(z)/p_\theta(x)\) is intractable
for the same reason.

### The evidence lower bound (ELBO)

The variational autoencoder (VAE) of Kingma and Welling introduces an **encoder** (or recognition
model) \(q_\phi(z \mid x)\), a Gaussian whose mean and variance are produced by a network, to
approximate the posterior. For any \(q_\phi\),

\[
\begin{aligned}
    \log p_\theta(x)
    &= \log \int q_\phi(z \mid x) \frac{p_\theta(x \mid z)p(z)}{q_\phi(z \mid x)}\, dz \\
    &\ge \mathbb{E}_{q_\phi(z \mid x)}\!\left[\log \frac{p_\theta(x \mid z)p(z)}{q_\phi(z \mid x)}\right]
    \qquad \text{(Jensen's inequality, since } \log \text{ is concave)} \\
    &= \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\!\left[\log p_\theta(x \mid z)\right]}_{\text{reconstruction}}
     - \underbrace{\mathrm{KL}\!\left(q_\phi(z \mid x) \,\|\, p(z)\right)}_{\text{regulariser}}
     \;=\; \mathcal{L}(\theta, \phi; x).
\end{aligned}
\]

This is the **ELBO**. A second derivation shows exactly how loose the bound is:

\[
    \log p_\theta(x) = \mathcal{L}(\theta, \phi; x) + \mathrm{KL}\!\left(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\right).
\]

Because the last KL is non-negative, maximising the ELBO over \(\phi\) pushes \(q_\phi\) towards the
true posterior, and maximising over \(\theta\) improves the model. The two terms have intuitive
roles: the reconstruction term asks that \(z\) carry enough information to rebuild \(x\); the KL
term keeps the encoder's distributions close to the prior, so that the latent space is smooth and
sampling \(z \sim p(z)\) produces sensible images.

### The reparameterisation trick

We need \(\nabla_\phi \mathbb{E}_{q_\phi(z \mid x)}[f(z)]\), but the expectation is over a
distribution that itself depends on \(\phi\), so we cannot simply differentiate through a sample.
The trick is to write the sample as a deterministic function of \(\phi\) and independent noise:

\[
    z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).
\]

Now \(\mathbb{E}_{q_\phi}[f(z)] = \mathbb{E}_{\epsilon}[f(\mu_\phi + \sigma_\phi \odot \epsilon)]\)
and the gradient moves inside the expectation. A single Monte Carlo sample of \(\epsilon\) per
data point gives a low-variance, unbiased gradient estimate.

For a diagonal Gaussian encoder and standard normal prior, the KL term has the closed form

\[
    \mathrm{KL}\!\left(\mathcal{N}(\mu, \mathrm{diag}\,\sigma^2) \,\|\, \mathcal{N}(0, I)\right)
    = \tfrac{1}{2}\sum_{j}\left(\mu_j^2 + \sigma_j^2 - \log \sigma_j^2 - 1\right).
\]

!!! example "Worked example: a VAE for CarRacing frames"
    A convolutional encoder maps a \(64 \times 64\) frame to \(\mu, \log\sigma^2 \in \mathbb{R}^{32}\);
    a deconvolutional decoder maps \(z\) back to an image. With a Gaussian decoder of fixed variance,
    \(-\log p_\theta(x \mid z)\) is a scaled squared error, so the loss per frame is
    "mean squared reconstruction error + KL". After training, the latent codes of consecutive frames
    trace a smooth path through \(\mathbb{R}^{32}\) as the car drives, and that path is what the
    memory model in Week 1 learns to predict.

```python
import torch, torch.nn as nn, torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, z_dim=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2), nn.ReLU(), nn.Conv2d(128, 256, 4, 2), nn.ReLU(),
            nn.Flatten())                                   # 64x64 input -> 256*2*2 = 1024
        self.mu, self.logvar = nn.Linear(1024, z_dim), nn.Linear(1024, z_dim)
        self.fc = nn.Linear(z_dim, 1024)
        self.dec = nn.Sequential(
            nn.Unflatten(1, (1024, 1, 1)),
            nn.ConvTranspose2d(1024, 128, 5, 2), nn.ReLU(), nn.ConvTranspose2d(128, 64, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, 2), nn.ReLU(), nn.ConvTranspose2d(32, 3, 6, 2), nn.Sigmoid())

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)   # reparameterisation
        return self.dec(self.fc(z)), mu, logvar

def vae_loss(x, x_hat, mu, logvar):
    recon = F.mse_loss(x_hat, x, reduction="sum")
    kl = 0.5 * torch.sum(mu.pow(2) + logvar.exp() - logvar - 1)
    return (recon + kl) / x.shape[0]
```

A VAE treats each frame independently. A world model also needs to know how latents **change over
time and under actions**. That is the job of a state-space model.


## Linear-Gaussian state-space models and the Kalman filter

### The model

A **state-space model** (SSM) has a hidden state \(z_t\) that evolves over time and emits
observations \(x_t\). With control inputs \(a_t\) it is a probabilistic world model in exactly the
sense of Week 1. The classic case is **linear-Gaussian**:

\[
\begin{aligned}
    z_{t+1} &= A z_t + B a_t + w_t, & w_t &\sim \mathcal{N}(0, Q) \quad \text{(transition / dynamics)}\\
    x_t &= C z_t + v_t, & v_t &\sim \mathcal{N}(0, R) \quad \text{(observation / emission)}
\end{aligned}
\]

\(A\) describes how the state evolves on its own, \(B\) how actions push it, \(C\) what part of the
state the sensor sees, and \(Q, R\) the process and sensor noise.

!!! example "Example: tracking a cart"
    Let \(z_t = (\text{position}, \text{velocity})\) with time step \(\Delta\), force input \(a_t\),
    and a sensor that measures position only:
    \[
        A = \begin{pmatrix} 1 & \Delta \\ 0 & 1 \end{pmatrix},\quad
        B = \begin{pmatrix} 0 \\ \Delta \end{pmatrix},\quad
        C = \begin{pmatrix} 1 & 0 \end{pmatrix}.
    \]
    Velocity is never observed directly, yet the filter below infers it from successive positions,
    just as a world model must infer a car's speed from successive frames.

### Filtering: predict, then update

**Filtering** means computing the belief \(p(z_t \mid x_{1:t}, a_{1:t-1})\) recursively. In a
linear-Gaussian model the belief stays Gaussian, \(\mathcal{N}(\mu_t, P_t)\), and the recursion is
the **Kalman filter**.

**Predict** (push the belief through the dynamics):

\[
    \mu_{t \mid t-1} = A\mu_{t-1} + B a_{t-1}, \qquad P_{t \mid t-1} = A P_{t-1} A^\top + Q.
\]

**Update** (correct with the new observation):

\[
\begin{aligned}
    S_t &= C P_{t \mid t-1} C^\top + R & &\text{(predicted observation covariance)}\\
    K_t &= P_{t \mid t-1} C^\top S_t^{-1} & &\text{(Kalman gain)}\\
    \mu_t &= \mu_{t \mid t-1} + K_t\left(x_t - C\mu_{t \mid t-1}\right) & &\text{(correct by the innovation)}\\
    P_t &= (I - K_t C) P_{t \mid t-1}.
\end{aligned}
\]

The **Kalman gain** balances trust between model and sensor. If the sensor is noisy (\(R\) large),
\(K_t\) is small and the filter mostly believes its prediction. If the model is uncertain (\(P\)
large), \(K_t\) is large and the filter follows the observation. The prediction step alone, applied
repeatedly without updates, is **open-loop imagination**: the mean follows the dynamics and the
covariance grows, which is the linear-Gaussian picture of compounding uncertainty.

### Mapping to world-model vocabulary

| Kalman filter | Learned world model |
| --- | --- |
| Transition \(A z + B a\) | Learned dynamics network (the **prior**) |
| Observation model \(C z\) | Decoder |
| Update step using \(x_t\) | Encoder that infers \(z_t\) from \(x_t\) (the **posterior**) |
| Predict without update | Imagined rollout |

The limitation is linearity: real image dynamics are nothing like \(x = Cz\). The next two sections
keep the structure and replace the matrices with neural networks.


## Deep state-space models: Deep Kalman Filters

Krishnan, Shalit and Sontag's **Deep Kalman Filter** (2015) keeps the state-space structure but
makes both transition and emission neural networks:

\[
    z_t \sim \mathcal{N}\!\left(G_\alpha(z_{t-1}, a_{t-1}),\, S_\beta(z_{t-1}, a_{t-1})\right), \qquad
    x_t \sim p_\theta(x_t \mid z_t).
\]

Exact filtering is no longer possible, so, as in the VAE, a recognition network
\(q_\phi(z_{1:T} \mid x_{1:T}, a_{1:T})\) approximates the posterior, and training maximises a
sequence ELBO:

\[
    \mathcal{L} = \sum_{t=1}^{T} \mathbb{E}_{q_\phi}\!\left[\log p_\theta(x_t \mid z_t)\right]
    - \sum_{t=1}^{T} \mathbb{E}_{q_\phi}\!\left[\mathrm{KL}\!\left(q_\phi(z_t \mid \cdot) \,\|\, p(z_t \mid z_{t-1}, a_{t-1})\right)\right].
\]

Read this carefully, because the same structure appears in every agent world model in Weeks 2–5:

- The **reconstruction** term trains the decoder and makes the latent informative about the image.
- The **KL** term compares the posterior (which has seen \(x_t\)) to the transition prior (which
  has not). It trains the dynamics to predict what the encoder will infer, and it stops the
  encoder from storing information the dynamics cannot explain.

The DKF paper applied the idea to counterfactual questions on patient health records ("what if this
treatment had been given?"), a reminder that world models are not only for games and robots.


## The RSSM in PlaNet: prior, posterior and deterministic state

Hafner et al.'s **PlaNet** (2018) learned a latent dynamics model from pixels on DeepMind Control
Suite tasks and planned in latent space with the cross-entropy method (Week 3), reaching
performance close to strong model-free agents with substantially fewer episodes. Its central
contribution is the **Recurrent State-Space Model** (RSSM), which Dreamer (Week 4) inherits.

### Why not purely stochastic or purely deterministic?

The paper compares design choices:

- A **purely deterministic** recurrent model (like an RNN) cannot represent several possible
  futures, and during planning it can exploit its own over-confident predictions.
- A **purely stochastic** SSM (like the DKF) has to pass all information through random samples at
  every step. Remembering something for many steps, such as which direction the track was curving,
  becomes hard because noise is injected each time.

The RSSM splits the state into two parts:

\[
\begin{aligned}
    h_t &= f_\theta(h_{t-1}, z_{t-1}, a_{t-1}) & &\text{deterministic state (a GRU)}\\
    z_t &\sim p_\theta(z_t \mid h_t) & &\text{prior: stochastic state predicted without seeing } x_t\\
    z_t &\sim q_\phi(z_t \mid h_t, x_t) & &\text{posterior: stochastic state inferred from the image}\\
    x_t &\sim p_\theta(x_t \mid h_t, z_t), \quad r_t \sim p_\theta(r_t \mid h_t, z_t) & &\text{decoder and reward head}
\end{aligned}
\]

The deterministic path \(h_t\) is a reliable memory that carries information across many steps. The
stochastic path \(z_t\) captures what is genuinely uncertain about the next step. The full model
state is the concatenation \(s_t = (h_t, z_t)\).

```text
  a_{t-1}, z_{t-1}
        │
  h_{t-1} ──GRU──► h_t ──► prior p(z_t | h_t)        (used when imagining)
                    │
                    └──┬─► posterior q(z_t | h_t, x_t) (used when observing)
                 x_t ──┘
```

### Training and use

Training uses the sequence ELBO from the previous section: reconstruct \(x_t\) and \(r_t\) from
\((h_t, z_t)\) with \(z_t\) from the posterior, and minimise \(\mathrm{KL}(q \,\|\, p)\) between
posterior and prior at each step. During **planning** there are no future images, so the model
rolls forward using only the prior. PlaNet also introduced **latent overshooting**, an extra loss
that asks the prior to match the posterior several steps ahead rather than just one, to improve
multi-step predictions.

PlaNet planned by sampling action sequences, imagining each one with the prior, and scoring them
by predicted reward, with no policy network at all. Dreamer (Week 4) keeps the RSSM but replaces
the online planner with an actor and critic trained inside the model.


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

All of these models are trained by an ELBO of the form

\[
    \mathcal{L} = \sum_t \mathbb{E}_q\!\left[\log p_\theta(x_t \mid s_t)\right] - \mathrm{KL}\!\left(q_\phi(z_t \mid \cdot) \,\|\, p_\theta(z_t \mid \cdot)\right).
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

A single RSSM step, in the same spirit (PyTorch, Gaussian latents):

```python
def rssm_step(h, z, a, x_embed=None):
    h = gru(torch.cat([z, a], -1), h)                       # deterministic path
    prior_mu, prior_std = prior_net(h).chunk(2, -1)
    if x_embed is None:                                     # imagining: sample from prior
        mu, std = prior_mu, F.softplus(prior_std) + 0.1
    else:                                                   # observing: sample from posterior
        mu, std = post_net(torch.cat([h, x_embed], -1)).chunk(2, -1)
        std = F.softplus(std) + 0.1
    z = mu + std * torch.randn_like(mu)                     # reparameterised sample
    return h, z
```


## Open source tools

- [PyTorch](https://github.com/pytorch/pytorch): worked example in the notes: a small VAE on CarRacing frames.
- [PlaNet reference code](https://github.com/google-research/planet): for reading, not necessarily running.


## Summary

- A latent variable model explains data through unobserved variables; its likelihood is
  intractable, so the VAE maximises the ELBO = reconstruction − KL(encoder ‖ prior).
- The reparameterisation trick \(z = \mu + \sigma\epsilon\) makes sampling differentiable.
- A state-space model adds time: hidden states evolve under actions and emit observations. In the
  linear-Gaussian case the Kalman filter alternates predict (dynamics) and update (observation),
  balanced by the Kalman gain.
- Deep state-space models replace the linear maps with networks and train with a sequence ELBO
  whose KL term aligns the posterior (has seen the image) with the prior (has not).
- The RSSM combines a deterministic recurrent path, for reliable memory, with a stochastic path,
  for uncertainty. It is the backbone of PlaNet and Dreamer.


## Check your understanding

??? question "Why is the reparameterisation trick needed?"
    Sampling is not differentiable with respect to its parameters. Writing \(z = \mu + \sigma\epsilon\) moves the randomness into \(\epsilon\), so gradients flow to \(\mu\) and \(\sigma\).

??? question "Why does the RSSM need both a deterministic and a stochastic path?"
    The deterministic path carries information reliably over many steps; the stochastic path represents uncertainty and multiple possible futures.

??? question "When imagining the future, does the RSSM use the prior or the posterior? Why?"
    The prior \(p(z_t \mid h_t)\), because the posterior needs the future observation \(x_t\), which does not exist during imagination.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** Why can a VAE not be trained by directly maximising \(\log p_\theta(x)\)?

- A. The prior \(p(z)\) is unknown
- B. The marginal \(p_\theta(x) = \int p_\theta(x \mid z)p(z)\,dz\) is intractable when the decoder is a neural network
- C. The decoder has no trainable parameters
- D. Maximum likelihood cannot be used for continuous data

??? success "Answer"
    **B.** The integral over a high-dimensional \(z\) through a non-linear decoder has no closed
    form. The prior is chosen by us (A), the decoder is trained (C), and maximum likelihood works
    fine for continuous data (D).

**Q2.** The ELBO equals \(\log p_\theta(x)\) exactly when:

- A. The decoder is linear
- B. The KL from the encoder to the prior is zero
- C. The latent dimension equals the data dimension
- D. The encoder \(q_\phi(z \mid x)\) equals the true posterior \(p_\theta(z \mid x)\)

??? success "Answer"
    **D.** \(\log p_\theta(x) = \mathcal{L} + \mathrm{KL}(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x))\),
    so the gap vanishes when \(q\) equals the true posterior. A zero KL to the *prior* (B) would
    mean the latent carries no information about \(x\).

**Q3.** In the ELBO, what is the main role of the term \(-\mathrm{KL}(q_\phi(z \mid x) \,\|\, p(z))\)?

- A. It keeps encoder distributions close to the prior so that the latent space is smooth and samples from the prior decode sensibly
- B. It measures how well the decoder reconstructs the image
- C. It makes the encoder deterministic
- D. It increases the latent dimension automatically

??? success "Answer"
    **A.** The KL is a regulariser towards the prior. Reconstruction quality is the other term
    (B). The KL actually discourages a deterministic, zero-variance encoder (C) and has no effect on
    dimension (D).

**Q4.** The reparameterisation trick writes \(z = \mu_\phi(x) + \sigma_\phi(x)\odot\epsilon\). Where does the randomness come from?

- A. From \(\mu_\phi\)
- B. From \(\sigma_\phi\)
- C. From \(\epsilon \sim \mathcal{N}(0, I)\), which does not depend on \(\phi\)
- D. From dropout in the encoder

??? success "Answer"
    **C.** Moving all randomness into parameter-free noise \(\epsilon\) makes \(z\) a deterministic,
    differentiable function of \(\phi\) for a fixed \(\epsilon\), so backpropagation works.

**Q5.** In the Kalman filter, the sensor noise covariance \(R\) is made very large. What happens to the Kalman gain \(K_t\) and the filter's behaviour?

- A. \(K_t\) becomes large and the filter follows the observations closely
- B. \(K_t\) becomes small and the filter relies mostly on its own prediction
- C. \(K_t\) is unchanged because it depends only on \(A\)
- D. The predicted covariance \(P_{t \mid t-1}\) becomes zero

??? success "Answer"
    **B.** \(K_t = P C^\top (C P C^\top + R)^{-1}\) shrinks as \(R\) grows: a noisy sensor is trusted
    less. \(K_t\) depends on \(P\), \(C\) and \(R\), not only \(A\) (C), and \(R\) does not affect the
    predict step (D).

**Q6.** If you run only the Kalman *predict* step for many time steps without any observations, what typically happens to the covariance \(P\)?

- A. It shrinks to zero
- B. It stays exactly constant
- C. It becomes negative
- D. It grows, reflecting increasing uncertainty about the state

??? success "Answer"
    **D.** Each predict step adds the process noise \(Q\) (and, for unstable \(A\), stretches
    uncertainty), with no update to reduce it. This is the linear-Gaussian analogue of imagined
    rollouts becoming less certain over the horizon. Covariances cannot be negative (C).

**Q7.** In a cart tracked with \(z = (\text{position}, \text{velocity})\) and \(C = (1\;\;0)\), how does the Kalman filter estimate velocity?

- A. It cannot; velocity is unobservable from this sensor
- B. Through the dynamics \(A\), which link successive positions to velocity, so the update corrects velocity via the position innovation
- C. By assuming velocity is always zero
- D. By setting \(R = 0\)

??? success "Answer"
    **B.** Velocity is not measured directly but it is *observable over time* because the dynamics
    couple it to position. The off-diagonal entries of \(P\) let a position error correct the velocity
    estimate. This mirrors how a world model infers speed from a sequence of frames.

**Q8.** In a deep state-space model's sequence ELBO, the term \(\mathrm{KL}(q_\phi(z_t \mid \cdot) \,\|\, p_\theta(z_t \mid z_{t-1}, a_{t-1}))\) compares:

- A. Two decoders
- B. The posterior, which has seen \(x_t\), with the transition prior, which has not
- C. The reward model with the value function
- D. The encoder with a fixed standard normal at every step

??? success "Answer"
    **B.** This KL trains the dynamics (prior) to predict what the encoder (posterior) infers, and
    stops the encoder storing information the dynamics cannot explain. Unlike the plain VAE, the
    prior here is the learned transition, not a fixed \(\mathcal{N}(0, I)\) (D).

**Q9.** According to the PlaNet paper, what is the main weakness of a purely stochastic state-space model that the RSSM addresses?

- A. It has too many parameters to train on a GPU
- B. It cannot be trained with an ELBO
- C. Remembering information over many steps is hard because noise is injected into the state at every step
- D. It cannot produce images

??? success "Answer"
    **C.** Passing all memory through random samples makes long-range information fragile. The
    RSSM adds a deterministic GRU path \(h_t\) that carries memory reliably, while \(z_t\) keeps the
    ability to represent uncertainty.

**Q10.** During planning with an RSSM, the agent imagines several steps into the future. Which distribution does it sample the stochastic state \(z_t\) from?

- A. The posterior \(q_\phi(z_t \mid h_t, x_t)\)
- B. The prior \(p_\theta(z_t \mid h_t)\)
- C. The standard normal \(\mathcal{N}(0, I)\), ignoring \(h_t\)
- D. The empirical distribution of training images

??? success "Answer"
    **B.** Future observations \(x_t\) do not exist during imagination, so the posterior (A) cannot
    be used. The prior conditions on \(h_t\), which carries the history and actions, unlike a fixed
    standard normal (C).


## Further reading

- [Kingma and Welling (2013), *Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114)
- [Krishnan, Shalit and Sontag (2015), *Deep Kalman Filters*](https://arxiv.org/abs/1511.05121)
- [Hafner et al. (2018), *Learning Latent Dynamics for Planning from Pixels* (PlaNet)](https://arxiv.org/abs/1811.04551)
