# Week 2: Latent State and Probabilistic Dynamics

## Learning objectives

By the end of this week, you should be able to:

- Derive the evidence lower bound (ELBO) of a latent-variable model and explain what each of its
  two terms trains. *(apply, analyse)*
- Carry out one predict-and-correct step of a Kalman filter by hand and predict how the gain
  responds to sensor and model noise. *(apply)*
- Explain why a learned latent dynamics model needs both a prior, used when imagining, and a
  posterior, used when observing, and how the KL term connects them. *(analyse)*
- Justify combining a deterministic and a stochastic path in a recurrent latent model.
  *(evaluate)*

## Scope and prerequisites

This week assumes Gaussian distributions, Bayes' rule, maximum likelihood, expectations and
matrix multiplication, together with Week 1's vocabulary of states, observations and actions.

!!! note "Background: KL divergence"
    For distributions \(q\) and \(p\) over the same variable,
    \(\mathrm{KL}(q \,\|\, p) = \mathbb{E}_{q}\!\left[\log q(z) - \log p(z)\right] \ge 0\), with
    equality only when \(q = p\). It is not symmetric. For two Gaussians it has a closed form,
    which is one reason Gaussian latent variables are common.

## Before this week

??? question "Why does a single image from a driving task not determine the state of the car?"
    An image shows positions but not velocities. Two cars at the same place can be moving at
    different speeds, so the next image cannot be predicted from one image alone. The task is
    partially observable (Week 1).

??? question "In the V-M-C design, why is the vision module trained without reward?"
    It is trained to reconstruct frames, which gives a learning signal at every pixel of every
    frame and makes the representation independent of the task. Only the small controller needs
    reward (Week 1).

## Latent-variable models and the evidence lower bound

A \(96 \times 96\) colour frame has 27,648 numbers, yet the situation it shows (where the car is,
how the track bends) can be described by far fewer. Predicting a small latent vector is cheaper
and easier than predicting every pixel. This section shows how to learn such a compression with a
probabilistic model, so that the compression can later be given dynamics.

### The generative model

A **latent-variable model** assumes that each observation \(o\) is generated from an unobserved
latent variable \(z\):

\[
    z \sim p(z) = \mathcal{N}(0, I), \qquad o \sim p_\theta(o \mid z).
\]

The **decoder** \(p_\theta(o \mid z)\) is a neural network, for example one that outputs the mean
of a Gaussian over pixels. Fitting \(\theta\) by maximum likelihood requires the marginal
likelihood

\[
    p_\theta(o) = \int p_\theta(o \mid z)\, p(z)\, dz,
\]

which cannot be computed: the integral is over a many-dimensional \(z\), and the integrand
contains a neural network. The posterior \(p_\theta(z \mid o) = p_\theta(o \mid z) p(z) / p_\theta(o)\)
cannot be computed for the same reason.

### The evidence lower bound

A **variational autoencoder** (VAE) introduces an **encoder** \(q_\phi(z \mid o)\), a Gaussian
whose mean and variance are produced by a second network, as an approximation to the posterior.
For any \(q_\phi\),

\[
\begin{aligned}
    \log p_\theta(o)
    &= \log \int q_\phi(z \mid o)\, \frac{p_\theta(o \mid z)\, p(z)}{q_\phi(z \mid o)}\, dz \\
    &\ge \mathbb{E}_{q_\phi(z \mid o)}\!\left[\log \frac{p_\theta(o \mid z)\, p(z)}{q_\phi(z \mid o)}\right]
    \qquad \text{(Jensen's inequality; } \log \text{ is concave)} \\
    &= \underbrace{\mathbb{E}_{q_\phi(z \mid o)}\!\left[\log p_\theta(o \mid z)\right]}_{\text{reconstruction}}
     - \underbrace{\mathrm{KL}\!\left(q_\phi(z \mid o) \,\|\, p(z)\right)}_{\text{KL to the prior}} .
\end{aligned}
\]

The right-hand side is the **evidence lower bound** (ELBO), written \(\mathcal{L}(\theta, \phi; o)\).
A second derivation states exactly how far below \(\log p_\theta(o)\) the bound lies:

\[
    \log p_\theta(o) = \mathcal{L}(\theta, \phi; o) + \mathrm{KL}\!\left(q_\phi(z \mid o) \,\|\, p_\theta(z \mid o)\right).
\]

The last term is non-negative, so the ELBO is a lower bound, and the gap is the error of the
encoder's approximation to the true posterior. Maximising the ELBO therefore does two things at
once: with respect to \(\phi\) it moves \(q_\phi\) towards the true posterior (with \(\theta\) fixed,
\(\log p_\theta(o)\) does not change, so any increase in the ELBO is a decrease in the gap), and
with respect to \(\theta\) it improves the model.

The two terms have distinct jobs:

- The **reconstruction** term asks that \(z\) carry enough information to rebuild \(o\).
- The **KL term** keeps each encoding close to the prior \(\mathcal{N}(0, I)\). Without it the
  encoder could place codes anywhere; reconstructions would still be good, but a \(z\) drawn from
  the prior would land in a region the decoder has never seen, and the decoded image would be
  meaningless.

### The reparameterisation trick

Training needs \(\nabla_\phi \mathbb{E}_{q_\phi(z \mid o)}[f(z)]\). The distribution being averaged
over depends on \(\phi\), and a sample drawn by a random-number generator has no derivative with
respect to the mean and variance that produced it. The **reparameterisation trick** writes the
sample as a deterministic function of \(\phi\) and independent noise:

\[
    z = \mu_\phi(o) + \sigma_\phi(o) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).
\]

Now \(\mathbb{E}_{q_\phi}[f(z)] = \mathbb{E}_{\epsilon}[f(\mu_\phi + \sigma_\phi \odot \epsilon)]\): the
expectation is over a fixed distribution, and the gradient can be moved inside it. A single sample
of \(\epsilon\) per data point gives an unbiased estimate of the gradient. For a diagonal Gaussian
encoder and a standard normal prior the KL term has the closed form

\[
    \mathrm{KL}\!\left(\mathcal{N}(\mu, \operatorname{diag}\sigma^2) \,\|\, \mathcal{N}(0, I)\right)
    = \tfrac{1}{2}\sum_{j}\left(\mu_j^2 + \sigma_j^2 - \log \sigma_j^2 - 1\right).
\]

!!! example "Worked example: the KL term for one latent dimension"
    Suppose the encoder outputs \(\mu = 1\) and \(\sigma = 0.5\) for one dimension. The KL term is
    \(\tfrac{1}{2}(1 + 0.25 - \log 0.25 - 1) = \tfrac{1}{2}(0.25 + 1.386) \approx 0.82\) nats. If the
    encoder instead outputs \(\mu = 0\), \(\sigma = 1\), the KL term is 0, but that dimension then
    carries no information about \(o\), because every observation is encoded identically. The ELBO
    balances the two: a dimension is worth using when the reconstruction gain exceeds its KL cost.

??? note "Source: the variational autoencoder"
    D. P. Kingma and M. Welling, "Auto-Encoding Variational Bayes", ICLR 2014,
    [arXiv:1312.6114](https://arxiv.org/abs/1312.6114); D. J. Rezende, S. Mohamed and D. Wierstra,
    "Stochastic Backpropagation and Approximate Inference in Deep Generative Models", ICML 2014,
    [arXiv:1401.4082](https://arxiv.org/abs/1401.4082).

A VAE treats each frame independently. A world model must also say how the latent **changes over
time and under actions**, which is the job of a state-space model.

## Filtering: predict, then correct

### The linear-Gaussian state-space model

A **state-space model** has a hidden state \(z_t\) that evolves over time and emits observations
\(o_t\). With actions \(a_t\) it is a probabilistic world model in exactly the sense of Week 1. The
classic case is **linear-Gaussian**:

\[
\begin{aligned}
    z_{t+1} &= A z_t + B a_t + w_t, & w_t &\sim \mathcal{N}(0, \Sigma_w) && \text{(transition)}\\
    o_t &= C z_t + v_t, & v_t &\sim \mathcal{N}(0, \Sigma_v) && \text{(observation)}
\end{aligned}
\]

\(A\) describes how the state evolves on its own, \(B\) how actions push it, \(C\) which part of the
state the sensor measures, and \(\Sigma_w\), \(\Sigma_v\) the process noise and sensor noise.

!!! example "Worked example: a cart with a position sensor"
    Let \(z_t = (\text{position}, \text{velocity})\), with time step \(\Delta\) seconds, a force
    input \(a_t\), and a sensor that measures position only:
    \[
        A = \begin{pmatrix} 1 & \Delta \\ 0 & 1 \end{pmatrix},\quad
        B = \begin{pmatrix} 0 \\ \Delta \end{pmatrix},\quad
        C = \begin{pmatrix} 1 & 0 \end{pmatrix}.
    \]
    Velocity is never measured. The filter below nevertheless infers it from successive positions,
    in the same way that a world model must infer a car's speed from successive frames.

### The Kalman filter

**Filtering** means computing the belief \(p(z_t \mid o_{1:t}, a_{1:t-1})\) recursively, one
observation at a time. In a linear-Gaussian model the belief stays Gaussian,
\(\mathcal{N}(\mu_t, \Sigma_t)\), and the recursion is the **Kalman filter**. Each step has two
parts.

**Predict**: push the belief through the dynamics.

\[
    \mu_{t \mid t-1} = A\mu_{t-1} + B a_{t-1}, \qquad \Sigma_{t \mid t-1} = A \Sigma_{t-1} A^\top + \Sigma_w .
\]

**Correct**: compare the predicted observation with the actual one and move the belief towards
the observation.

\[
\begin{aligned}
    S_t &= C \Sigma_{t \mid t-1} C^\top + \Sigma_v && \text{(covariance of the predicted observation)}\\
    K_t &= \Sigma_{t \mid t-1} C^\top S_t^{-1} && \text{(Kalman gain)}\\
    \mu_t &= \mu_{t \mid t-1} + K_t\left(o_t - C\mu_{t \mid t-1}\right) && \text{(correction by the prediction error)}\\
    \Sigma_t &= (I - K_t C)\, \Sigma_{t \mid t-1}.
\end{aligned}
\]

The **Kalman gain** sets how much the belief trusts the sensor relative to the prediction. When
the sensor is noisy (\(\Sigma_v\) large), \(S_t\) is large, the gain is small, and the filter mostly
keeps its prediction. When the prediction is uncertain (\(\Sigma_{t \mid t-1}\) large), the gain is
large and the filter follows the observation.

!!! example "Worked example: one correction in one dimension"
    Suppose a scalar state is predicted as \(\mu_{t \mid t-1} = 2.0\) with variance
    \(\Sigma_{t \mid t-1} = 1.0\), the sensor measures the state directly (\(C = 1\)) with noise
    variance \(\Sigma_v = 0.25\), and the reading is \(o_t = 3.0\). Then \(S_t = 1.25\),
    \(K_t = 1.0 / 1.25 = 0.8\), \(\mu_t = 2.0 + 0.8 \times (3.0 - 2.0) = 2.8\) and
    \(\Sigma_t = (1 - 0.8) \times 1.0 = 0.2\). The corrected belief lies close to the reading because
    the sensor is four times less noisy than the prediction, and its variance is smaller than both.

Two further facts matter for world models.

- **Unmeasured quantities are inferred through correlation.** In the cart example the sensor sees
  only position, yet the velocity estimate improves. The predict step makes position depend on
  velocity (\(A\) adds \(\Delta \times\) velocity to position), so \(\Sigma_{t \mid t-1}\) acquires a
  covariance between them, and the gain \(K_t\) then has a non-zero velocity entry: a position
  error is partly attributed to a wrong velocity.
- **Predicting without correcting is imagination.** Applying the predict step repeatedly without
  observations is an open-loop rollout of the model. The mean follows the dynamics, and the
  covariance grows at every step, because \(\Sigma_w\) is added each time and \(A\) spreads the
  existing uncertainty. This is the linear-Gaussian picture of how uncertainty accumulates in an
  imagined future.

| Kalman filter | Learned world model |
| --- | --- |
| transition \(A z + B a\) | learned dynamics network (the **prior**) |
| observation model \(C z\) | decoder |
| correct step using \(o_t\) | inference network that uses \(o_t\) (the **posterior**) |
| predict without correcting | imagined rollout |

??? note "Source: the Kalman filter"
    R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems", *Journal of Basic
    Engineering* 82(1), 1960, [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552).

Real image dynamics are far from linear, and an image is not \(C z\) plus noise. The next section
keeps the structure of the filter and replaces the matrices with neural networks.

## Deterministic and stochastic paths in a learned latent model

### Neural state-space models and the sequence ELBO

Replace the transition and the observation model by networks:

\[
    z_t \sim p_\theta(z_t \mid z_{t-1}, a_{t-1}), \qquad o_t \sim p_\theta(o_t \mid z_t).
\]

Exact filtering is no longer possible. As in the VAE, an inference network
\(q_\phi(z_t \mid z_{t-1}, a_{t-1}, o_t)\) approximates the posterior, and training maximises a
sequence version of the ELBO:

\[
    \mathcal{L} = \sum_{t=1}^{T} \mathbb{E}_{q_\phi}\!\left[\log p_\theta(o_t \mid z_t)\right]
    - \sum_{t=1}^{T} \mathbb{E}_{q_\phi}\!\left[\mathrm{KL}\!\left(q_\phi(z_t \mid z_{t-1}, a_{t-1}, o_t) \,\|\, p_\theta(z_t \mid z_{t-1}, a_{t-1})\right)\right].
\]

The structure is the same as the Kalman filter's:

- The **posterior** \(q_\phi\) is the corrected belief: it has seen \(o_t\).
- The **prior** \(p_\theta(z_t \mid z_{t-1}, a_{t-1})\) is the predicted belief: it has not.
- The **KL term** compares the two at every step. Minimising it trains the prior to predict what
  the posterior will infer once the observation arrives, and it discourages the posterior from
  storing information that the prior cannot predict.

The prior is the part used for imagination: when the model rolls forward into the future, there
are no future observations, so only the prior can be sampled.

??? note "Source: neural state-space models"
    R. G. Krishnan, U. Shalit and D. Sontag, "Deep Kalman Filters", 2015,
    [arXiv:1511.05121](https://arxiv.org/abs/1511.05121). The authors apply the model to
    counterfactual questions on patient records.

### Why both a deterministic and a stochastic path

A purely stochastic model must pass everything it remembers through a random sample at every
step. Information that is needed many steps later (which door hid the key; which way the track was
curving) is corrupted by fresh noise each time it is passed on, so remembering it is difficult. A
purely deterministic recurrent network remembers reliably but predicts a single future; when the
future is uncertain, a deterministic model trained with squared error predicts the average of the
possible futures, which may be a future that cannot happen (half a platform), and a planner can
exploit its over-confident predictions.

The **recurrent state-space model** (RSSM) splits the latent state into two parts:

\[
\begin{aligned}
    h_t &= f_\theta(h_{t-1}, z_{t-1}, a_{t-1}) && \text{deterministic state (a recurrent network)}\\
    z_t &\sim p_\theta(z_t \mid h_t) && \text{prior: stochastic state without the observation}\\
    z_t &\sim q_\phi(z_t \mid h_t, o_t) && \text{posterior: stochastic state with the observation}\\
    \hat o_t &\sim p_\theta(o_t \mid h_t, z_t), \quad \hat r_t \sim p_\theta(r_t \mid h_t, z_t) && \text{decoder and reward head}
\end{aligned}
\]

![One step of a recurrent state-space model: the deterministic update, the prior, the posterior and the KL term between them.](assets/figures/w2-rssm.svg)

The deterministic path \(h_t\) is a reliable memory that carries information across many steps.
The stochastic path \(z_t\) represents what is uncertain about the current step, and sampling it
lets the model produce different futures on different rollouts. The model's state is the pair
\((h_t, z_t)\).

Training uses the sequence ELBO: reconstruct \(o_t\) and \(r_t\) from \((h_t, z_t)\) with \(z_t\)
sampled from the posterior, and minimise the KL from the posterior to the prior at each step.
Imagining uses only the prior.

!!! example "Worked example: what each path contributes"
    A corridor has a red or blue key at the start, chosen at random, and a door at the end that
    opens only for the matching key colour. When the key is first seen, the posterior encodes its
    colour in \(z_t\), and the recurrent update copies that information into \(h_t\). Fifty steps
    later, the door's behaviour is predicted from \(h_t\), which has carried the colour without being
    resampled. Before the key is seen, the prior must assign probability to both colours; a
    stochastic \(z_t\) can do that, while a deterministic state would predict a single averaged
    "purple" key.

??? note "Source: the recurrent state-space model"
    D. Hafner, T. Lillicrap, I. Fischer, R. Villegas, D. Ha, H. Lee and J. Davidson, "Learning
    Latent Dynamics for Planning from Pixels", ICML 2019,
    [arXiv:1811.04551](https://arxiv.org/abs/1811.04551). The agent in the paper (PlaNet) plans in
    the latent space with the cross-entropy method of Week 3, and the authors report that it
    approaches the final performance of strong model-free agents on DeepMind Control Suite tasks
    from pixels while using substantially fewer episodes. They also compare purely deterministic
    and purely stochastic variants and propose a multi-step "latent overshooting" loss.

## Runnable example: tracking a cart

The program below is runnable with NumPy alone:
[week2_kalman_cart.py](examples/week2_kalman_cart.py). It filters 30 noisy position readings of a
cart moving at about 1 m/s, starting from a belief that knows nothing about the velocity, and then
runs the predict step for 20 steps without observations.

```python
--8<-- "week2_kalman_cart.py"
```

Output:

```text
 step | true vel | est. vel | std of vel | gain on pos | gain on vel
    1 |     1.00 |     0.02 |      0.996 |       0.953 |       0.094
    2 |     1.01 |     0.06 |      0.945 |       0.540 |       0.956
    5 |     0.93 |     0.09 |      0.572 |       0.466 |       1.315
   10 |     0.97 |     0.84 |      0.247 |       0.333 |       0.517
   30 |     0.93 |     1.05 |      0.112 |       0.165 |       0.133

open-loop prediction (no observations): standard deviation of position
   1 steps ahead: 0.099 m
   5 steps ahead: 0.137 m
  10 steps ahead: 0.194 m
  20 steps ahead: 0.334 m
```

The velocity estimate starts near zero with a standard deviation of 1 m/s and approaches the true
velocity within ten readings, although velocity is never measured. The gain on velocity is near
zero at step 1, when position and velocity are not yet correlated in the belief, and becomes large
once the predict step has created that correlation. As the belief sharpens, both gains fall: the
filter relies more on its own predictions. In the open-loop phase, the position uncertainty more
than triples over 20 steps.

## Practice problems

??? question "Problem 1: a sensor that fails"
    The cart's position sensor fails for steps 11 to 20 and then recovers.

    1. Predict the shape of the velocity standard deviation and of the gain on position over steps
       1 to 30, before running any code.
    2. Modify `week2_kalman_cart.py` to skip the correct step for those steps and check the
       prediction.
    3. A colleague proposes to fill the missing readings with the last valid reading instead of
       skipping the correct step. Explain what error this introduces.

??? question "Problem 2: diagnosing a VAE"
    A VAE trained on driving frames produces sharp reconstructions, but images decoded from
    \(z \sim \mathcal{N}(0, I)\) are meaningless. The training log shows that the KL term is about
    300 nats per frame for a 32-dimensional latent.

    Explain what the encoder is doing, which term of the ELBO the problem comes from, and propose
    two checks (one on the encoder's outputs, one on the decoder) that would confirm the
    explanation.

## Summary

- A latent-variable model explains observations through unobserved variables. Its likelihood
  cannot be computed, so the VAE maximises the ELBO, which is reconstruction minus the KL from the
  encoder to the prior. The gap between the ELBO and the log-likelihood is the encoder's error.
- The reparameterisation \(z = \mu + \sigma \odot \epsilon\) makes sampling differentiable with respect to
  the encoder's outputs.
- A state-space model adds time: a hidden state evolves under actions and emits observations. The
  Kalman filter alternates prediction through the dynamics with correction by the observation,
  weighted by the gain; unmeasured quantities are inferred through correlations that the
  prediction creates.
- Learned state-space models replace the matrices with networks and train with a sequence ELBO.
  The KL term trains the prior, which is used for imagination, to predict what the posterior
  infers from observations.
- The RSSM combines a deterministic recurrent path, for reliable memory, with a stochastic path,
  for uncertainty about the future.

## Check your understanding

??? question "Why is the reparameterisation trick needed?"
    A sample drawn by a random-number generator has no derivative with respect to the mean and
    variance that produced it. Writing \(z = \mu + \sigma \odot \epsilon\) moves the randomness into
    \(\epsilon\), so gradients reach \(\mu\) and \(\sigma\).

??? question "When imagining the future, does the RSSM sample from the prior or the posterior, and why?"
    From the prior \(p_\theta(z_t \mid h_t)\), because the posterior requires the observation
    \(o_t\), which does not exist for an imagined future step.

??? question "Why does a Kalman filter that measures only position still improve its velocity estimate?"
    The predict step makes position depend on velocity, so the belief acquires a covariance between
    them. The gain then attributes part of each position error to a wrong velocity and corrects it.

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** A VAE is trained with the KL term removed from its loss, leaving only reconstruction. Which outcome is most likely?

- A. Reconstructions become blurry, because the encoder loses information
- B. Nothing changes, because the KL term only regularises the encoder
- C. Reconstructions stay sharp, but decoded prior samples look poor
- D. Training stalls, because the reconstruction gradient vanishes without it

??? success "Answer"
    **C.** Without the KL term the encoder can place codes anywhere that helps reconstruction. The
    decoder then never sees the region where \(\mathcal{N}(0, I)\) puts its samples, so decoding a
    prior sample gives a meaningless image.

    - A: This reverses the effect. Removing the KL term removes a constraint, so the encoder can
      keep more information, not less.
    - B: "Only a regulariser" understates its role: it is what makes the prior a usable source of
      new samples.
    - D: The reconstruction term has its own gradient, which does not depend on the KL term.

**Q2.** A student draws \(z\) with a library call `z = normal(mu, sigma)` and finds that no gradient reaches the encoder through \(z\). What is the best explanation?

- A. The Gaussian density has no derivative with respect to its mean
- B. The sample is not written as a function of the mean and the spread
- C. The KL term between two Gaussians has no closed form to differentiate
- D. Sampling makes the loss non-convex, so gradient descent cannot start

??? success "Answer"
    **B.** The library call returns a number with no recorded dependence on `mu` and `sigma`.
    Writing \(z = \mu + \sigma \odot \epsilon\) with \(\epsilon\) drawn separately makes \(z\) a
    differentiable function of both.

    - A: The Gaussian density is smooth in its mean. The problem is the sampling operation, not the
      density.
    - C: The Gaussian KL does have a closed form, and it does not involve the sample \(z\).
    - D: Non-convexity affects where gradient descent ends up, not whether a gradient exists.

**Q3.** With the decoder parameters \(\theta\) held fixed, a further epoch of encoder training raises the ELBO on a frame by 2 nats. What has changed?

- A. The decoder now assigns 2 nats more log-likelihood to the frame
- B. The prior has moved 2 nats closer to the encoder's distribution
- C. The bound has become 2 nats looser than it was before the epoch
- D. The encoder is now 2 nats closer, in KL, to the true posterior

??? success "Answer"
    **D.** \(\log p_\theta(o) = \mathcal{L} + \mathrm{KL}(q_\phi \,\|\, p_\theta(z \mid o))\). With \(\theta\)
    fixed the left side is constant, so a 2-nat rise in \(\mathcal{L}\) is a 2-nat fall in the KL to
    the true posterior.

    - A: The log-likelihood depends only on \(\theta\), which did not change.
    - B: The prior \(\mathcal{N}(0, I)\) is fixed and is not trained.
    - C: A higher ELBO under a fixed likelihood means the gap has shrunk, so the bound is tighter.

**Q4.** A Kalman filter's position sensor is replaced by one whose noise variance is ten times larger. How does the filter respond?

- A. The gain rises, because noisier readings need more correction
- B. The gain stays the same, because it depends only on the dynamics
- C. The filter ignores its predictions and averages the readings instead
- D. The gain falls, so the belief relies more on the model's prediction

??? success "Answer"
    **D.** A larger \(\Sigma_v\) increases \(S_t\), and \(K_t = \Sigma_{t \mid t-1} C^\top S_t^{-1}\)
    shrinks. Each reading moves the belief less.

    - A: This reverses the logic of the gain. Noisy readings deserve less weight, not more.
    - B: The gain depends on both the predicted covariance and the sensor noise through \(S_t\).
    - C: The filter always combines prediction and reading; a noisier sensor shifts the balance
      towards the prediction.

**Q5.** The cart filter receives no readings for 20 steps and runs only its predict step. What happens to the belief?

- A. The mean follows the dynamics while the position variance grows each step
- B. The mean follows the dynamics while the variance shrinks as the model settles
- C. The mean and the variance both stay at their values from the last reading
- D. The mean drifts towards zero while the variance stays where it was

??? success "Answer"
    **A.** Each predict step moves the mean by \(A\mu + Ba\) and sets the covariance to
    \(A\Sigma A^\top + \Sigma_w\), which adds process noise and spreads velocity uncertainty into
    position. The runnable example shows the position standard deviation more than tripling.

    - B: Only the correct step shrinks the variance. Without readings, nothing reduces uncertainty.
    - C: The predict step changes both the mean and the variance; a belief is not frozen when
      readings stop.
    - D: The mean follows the model's dynamics, which carry the cart forward at its estimated
      velocity rather than pulling it to zero.

**Q6.** The cart filter measures only position, yet its velocity estimate converges. Which part of the filter makes this possible?

- A. The observation matrix \(C\), which also measures a little velocity
- B. The position-velocity covariance created by the predict step
- C. The process noise \(\Sigma_w\), which carries velocity information in
- D. The control matrix \(B\), which reveals velocity whenever a force acts

??? success "Answer"
    **B.** Prediction adds velocity times \(\Delta\) to position, so the predicted covariance links
    the two. The gain then has a non-zero velocity entry, and position errors correct the velocity.

    - A: \(C = (1 \; 0)\) has a zero for velocity; the sensor measures position only.
    - C: Process noise adds uncertainty; it carries no information about the true velocity.
    - D: In the example the force is zero, yet velocity is still inferred, so \(B\) is not the
      mechanism.

**Q7.** An RSSM is asked to imagine 15 steps into the future from its current state. Which distribution generates the stochastic state at each imagined step, and why?

- A. The posterior, because it is the more accurate of the two distributions
- B. The posterior, because the KL term has made the prior and posterior equal
- C. The prior, because the posterior is used only while the model is training
- D. The prior, because the posterior needs observations that do not exist yet

??? success "Answer"
    **D.** The posterior \(q_\phi(z_t \mid h_t, o_t)\) conditions on the observation \(o_t\). An imagined
    step has no observation, so only the prior \(p_\theta(z_t \mid h_t)\) can be sampled.

    - A: The posterior is more accurate where it can be computed, but it cannot be computed without
      \(o_t\).
    - B: Training makes the prior predict the posterior, but they are never exactly equal; the
      posterior still requires an observation.
    - C: The posterior is also used when acting in the real environment, to infer the state from
      the current observation. The reason is the missing observation, not the training phase.

**Q8.** In the sequence ELBO, the KL term compares the posterior \(q_\phi(z_t \mid \cdot, o_t)\) with the prior \(p_\theta(z_t \mid \cdot)\) at every step. What does minimising it achieve?

- A. It trains the prior to predict what the posterior infers from \(o_t\)
- B. It trains the decoder to reconstruct the observation \(o_t\) from \(z_t\)
- C. It forces the latent state to follow a standard normal distribution
- D. It trains the reward head to predict rewards from the latent state

??? success "Answer"
    **A.** The prior has not seen \(o_t\) and the posterior has. Pulling them together makes the
    prior a good predictor of the next latent, which is what imagination relies on, and discourages
    the posterior from encoding what cannot be predicted.

    - B: Reconstruction is the job of the other term of the ELBO.
    - C: In a VAE the prior is \(\mathcal{N}(0, I)\), but here the prior is the learned transition,
      which changes with \(h_t\) and the action.
    - D: The reward head is trained by its own likelihood term, not by the KL.

**Q9.** In a corridor task, the colour of a key seen at the start determines which door opens 50 steps later. Why would a purely stochastic latent model find this harder than an RSSM?

- A. A stochastic model cannot represent a binary fact such as a key colour
- B. A stochastic model has no decoder, so it cannot show the key's colour
- C. Its memory must pass through a noisy sample at each of the 50 steps
- D. Its KL term forces the latent to discard anything observed in earlier steps

??? success "Answer"
    **C.** In a purely stochastic model, the only route for information from step 1 to step 50 is
    a chain of 50 random samples, each of which can corrupt it. The RSSM's deterministic path
    carries it without resampling.

    - A: A stochastic latent can represent a binary fact; the difficulty is keeping it intact over
      many noisy steps.
    - B: Both kinds of model have decoders. Rendering the key is not the issue.
    - D: The KL term discourages storing unpredictable information. A key colour, once seen, is
      predictable from then on.

**Q10.** In a game, a platform appears with probability 0.5 after each jump. A purely deterministic latent model is trained with squared error on such data. What will its predictions tend to show?

- A. A platform every time, because it was seen in half of the training data
- B. No platform ever, because that is the safer choice for the loss
- C. A faded half-platform, the average of the two possible futures
- D. A different random choice on each rollout, matching the true probability

??? success "Answer"
    **C.** Squared error is minimised by the mean of the targets. With no way to represent two
    distinct futures, a deterministic model predicts their average, which matches neither.

    - A: Predicting a platform every time would have a larger squared error than predicting the
      average.
    - B: Predicting no platform every time is also worse than the average under squared error.
    - D: Different futures on different rollouts require a stochastic state. A deterministic model
      produces the same prediction every time.

## Open source tools

- [PyTorch](https://pytorch.org/): for implementing a small VAE on CarRacing frames collected with
  the Week 1 environment loop.
- [Recurrent state-space model reference code](https://github.com/google-research/planet): for
  reading the model and losses described above.

## Further reading

- [Kingma and Welling (2014), *Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114)
- [Krishnan, Shalit and Sontag (2015), *Deep Kalman Filters*](https://arxiv.org/abs/1511.05121)
- [Hafner et al. (2019), *Learning Latent Dynamics for Planning from Pixels*](https://arxiv.org/abs/1811.04551)
- [Kalman (1960), *A New Approach to Linear Filtering and Prediction Problems*](https://doi.org/10.1115/1.3662552)
