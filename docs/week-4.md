# Week 4: Learning Behaviours in Imagination: The Dreamer Family

## Learning objectives

By the end of this week, you should be able to:

- Trace the full Dreamer loop: collect data, train the world model, imagine, train the actor-critic.
- Explain how gradients flow through imagined rollouts.
- Identify the robustness tricks in DreamerV3 and why they matter for fixed hyperparameters.


## Scope and prerequisites

Week 2 RSSM; Week 3 primer on value functions, TD learning, policy gradient and
actor-critic.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Recap: RSSM; why learn a policy instead of planning with CEM |
| 25 min | Imagination rollouts, lambda-returns, actor and critic losses |
| 20 min | DreamerV2: categorical latents and KL balancing |
| 20 min | DreamerV3: symlog, free bits and fixed hyperparameters across domains |
| 10 min | Demo: DreamerV3 training curves |


## Recap: RSSM; why learn a policy instead of planning with CEM

Week 2 introduced the RSSM: a deterministic recurrent state \(h_t\), a stochastic state \(z_t\)
with a prior \(p(z_t \mid h_t)\) for imagining and a posterior \(q(z_t \mid h_t, x_t)\) for
observing, plus decoder and reward heads. PlaNet used it with CEM planning (Week 3): at every real
step, sample hundreds of action sequences, imagine each, refit, act.

Online planning has two weaknesses.

1. **Cost at decision time.** CEM evaluates thousands of imagined trajectories for every real
   action.
2. **Short horizon.** The planner only sees rewards within its horizon \(H\) (12 steps in PlaNet).
   Anything that pays off later is invisible.

Hafner et al.'s **Dreamer** (2019) keeps the RSSM but replaces the planner with an **actor** and a
**critic** trained entirely on imagined trajectories. Acting becomes a single forward pass of the
actor, and the critic's value estimate accounts for rewards beyond the imagination horizon. This
is the Dyna idea from Week 1, carried out in a learned latent space.

### The Dreamer loop

Dreamer repeats three processes, which can run in parallel:

```text
┌───────────────────────────┐     ┌───────────────────────────┐     ┌──────────────────────────┐
│ 1. Environment interaction│ ──► │ 2. World model learning   │ ──► │ 3. Behaviour learning    │
│ act with actor, store     │     │ train RSSM on replayed    │     │ imagine H steps from     │
│ (x, a, r) in replay buffer│     │ sequences (ELBO-style)    │     │ posterior states; train  │
└───────────────────────────┘     └───────────────────────────┘     │ actor and critic         │
             ▲                                                      └────────────┬─────────────┘
             └───────────────────────── improved actor ◄────────────────────────┘
```

1. **Interact.** Run the actor in the real environment, encoding each observation with the
   posterior to get the latent state. Store sequences in a replay buffer.
2. **Learn the world model.** Sample batches of sequences and train encoder, RSSM, decoder, reward
   head (and, from V2, a "continue" head predicting episode termination) with the losses of Week 2.
3. **Learn behaviour in imagination.** Take the posterior states from the batch as starting points,
   roll the RSSM forward for \(H = 15\) steps using the prior and the actor's actions, and train the
   actor and critic on these imagined trajectories. No pixels are decoded during imagination.


## Imagination rollouts, lambda-returns, actor and critic losses

### Imagined trajectories

From a start state \(s_0 = (h_0, z_0)\) taken from real data, Dreamer generates

\[
    a_\tau \sim \pi_\psi(a_\tau \mid s_\tau), \qquad
    s_{\tau+1} \sim p_\theta(s_{\tau+1} \mid s_\tau, a_\tau), \qquad
    \hat r_\tau = r_\theta(s_\tau),
\]

for \(\tau = 0, \dots, H\). Thousands of such trajectories run in parallel on a GPU, because each
step is just a few small network evaluations in a compact latent space.

### Lambda-returns: the critic's target

The critic \(v_\xi(s)\) should predict the return of imagined trajectories. With only \(H\) steps of
imagined reward, we bootstrap from the critic itself. Rather than choosing between a one-step target
(\(r + \gamma v\), low variance but biased) and an \(H\)-step target (less biased but higher
variance), the **\(\lambda\)-return** blends all \(n\)-step targets:

\[
    V^\lambda_\tau = \hat r_\tau + \gamma \left[(1-\lambda)\, v_\xi(s_{\tau+1}) + \lambda\, V^\lambda_{\tau+1}\right],
    \qquad V^\lambda_H = v_\xi(s_H).
\]

With \(\lambda = 0\) this is the one-step TD target; with \(\lambda = 1\) it is the full imagined return
plus a bootstrap at the end. Dreamer uses \(\lambda = 0.95\). (Termination is handled by multiplying
\(\gamma\) by the predicted probability that the episode continues.)

**Critic loss:** regress \(v_\xi(s_\tau)\) towards \(\operatorname{sg}(V^\lambda_\tau)\), where
\(\operatorname{sg}\) is stop-gradient: the target is treated as a constant.

### Actor loss and how gradients flow

The actor should choose actions that maximise \(V^\lambda\). There are two ways to compute the
gradient, and the Dreamer versions differ in which they use.

**Dynamics backpropagation (DreamerV1).** For continuous actions sampled with the
reparameterisation trick, every imagined state is a differentiable function of earlier actions:

```text
ψ ──► a_0 ──► s_1 ──► a_1 ──► s_2 ──► ... ──► s_H
         ╲        ╲        ╲
          r̂_0      r̂_1      r̂_2 ... v(s_H)   ──► V^λ_0
```

The actor loss is \(-\sum_\tau V^\lambda_\tau\), and its gradient is computed by backpropagating
through the reward head, value head **and the learned dynamics** all the way to the actor's
parameters. The world model is frozen for this step: gradients pass through it but only update
\(\psi\). This "analytic" gradient is low-variance and is possible only because the simulator is a
neural network.

**REINFORCE (DreamerV2 on Atari, DreamerV3 everywhere).** Discrete actions cannot be
reparameterised, and long backpropagation chains can be unstable. The score-function estimator
from Week 3 avoids differentiating through the model:

\[
    \mathcal{L}(\psi) = -\sum_\tau \operatorname{sg}\!\left(V^\lambda_\tau - v_\xi(s_\tau)\right) \log \pi_\psi(a_\tau \mid s_\tau) \;-\; \eta\, \mathrm{H}\!\left[\pi_\psi(\cdot \mid s_\tau)\right].
\]

The advantage \(V^\lambda_\tau - v_\xi(s_\tau)\) says whether the imagined outcome was better than
expected; the entropy bonus \(\eta \mathrm{H}\) keeps the policy exploring.

DreamerV1 learned 20 visual continuous-control tasks from the DeepMind Control Suite from pixels,
exceeding the data efficiency and final performance of prior model-based and model-free agents.


## DreamerV2: categorical latents and KL balancing

DreamerV2 (Hafner et al., 2020) was the first agent to reach human-level performance on the 55-game
Atari benchmark by learning behaviours inside a separately trained world model. Two changes to the
RSSM mattered most.

### Categorical latents

The stochastic state \(z_t\) becomes a vector of **32 categorical variables, each with 32 classes**,
rather than a Gaussian. A sample is 32 one-hot vectors, flattened. Why might this help?

- Atari dynamics are often **multimodal** and discontinuous (an enemy appears or does not). A
  categorical can put mass on several distinct outcomes; a single Gaussian cannot.
- The paper argues that categoricals are easier to optimise and act as a useful inductive bias.

Sampling a categorical is not differentiable, so DreamerV2 uses **straight-through gradients**:
in the forward pass use the one-hot sample; in the backward pass use the gradient of the softmax
probabilities, as if the sample were the probabilities. (VQ-VAE in Week 6 uses a similar trick.)

### KL balancing

The world-model KL term \(\mathrm{KL}(q(z_t \mid h_t, x_t) \,\|\, p(z_t \mid h_t))\) has two jobs:
train the **prior** towards the posterior (good predictions), and regularise the **posterior**
towards the prior (do not encode unpredictable details). We usually want the first much more than
the second: we do not want a poorly trained prior to drag the representation down. **KL balancing**
computes the same KL twice with stop-gradients in different places and weights them:

\[
    \mathcal{L}_{\mathrm{KL}} = \alpha\, \mathrm{KL}\!\left(\operatorname{sg}(q) \,\|\, p\right) + (1-\alpha)\, \mathrm{KL}\!\left(q \,\|\, \operatorname{sg}(p)\right),
    \qquad \alpha = 0.8.
\]

The first term trains only the prior, the second only the posterior.


## DreamerV3: symlog, free bits and fixed hyperparameters across domains

Most RL algorithms need their hyperparameters retuned for each new domain, mainly because rewards,
observations and returns have wildly different scales. DreamerV3 (Hafner et al., 2023; published in
*Nature* in 2025) uses **one fixed configuration** across more than 150 tasks in diverse domains,
including Atari, continuous control from pixels and proprioception, DMLab and Minecraft. It was the
first algorithm to collect diamonds in Minecraft from scratch, without human data or curricula.
The key changes are robustness tricks.

| Trick | Problem it solves | How |
| --- | --- | --- |
| **symlog predictions** | Inputs and targets range over orders of magnitude (rewards of 0.01 vs 1000) | Encoder inputs and decoder targets pass through \(\operatorname{symlog}(x) = \operatorname{sign}(x)\ln(\lvert x\rvert + 1)\), inverted by \(\operatorname{symexp}\) |
| **symexp two-hot** for reward and value | Squared-error regression on large targets gives huge, unstable gradients | Predict a softmax over exponentially spaced bins; train with cross-entropy against a "two-hot" target splitting mass between the two nearest bins |
| **KL balancing + free bits** | The KL term can dominate and collapse the representation to something trivial | \(\beta_{\text{dyn}} = 1\), \(\beta_{\text{rep}} = 0.1\); KL terms below 1 nat are clipped (no gradient), so the model is not pushed to compress further once it is already close |
| **Unimix categoricals** | Near-deterministic categoricals give infinite or spiky KLs and log-probabilities | Mix 1% uniform into every categorical (latents and actor) |
| **Return normalisation** | Advantage scale differs across tasks, so a fixed entropy weight is too strong or too weak | Divide returns by \(\max(1, S)\), where \(S\) is the range between the 5th and 95th percentile of returns (EMA-smoothed); fixed entropy \(\eta = 3\times10^{-4}\) |

Notice the common theme: each trick makes the size of the gradients **independent of the scale of
the task**, so the same learning rates and loss weights work everywhere. The return normalisation
only scales *down* large returns; small returns below the threshold are left alone so that noise is
not amplified in sparse-reward tasks.

!!! tip "What changed from V1 to V3"
    | | DreamerV1 | DreamerV2 | DreamerV3 |
    | --- | --- | --- | --- |
    | Stochastic latent | Gaussian | 32 × 32 categorical | Categorical with 1% unimix |
    | KL | Plain, free nats | KL balancing (\(\alpha = 0.8\)) | \(\beta_{\text{dyn}} = 1, \beta_{\text{rep}} = 0.1\), free bits 1 nat |
    | Actor gradient | Dynamics backprop | REINFORCE (Atari), backprop (control) | REINFORCE for all actions |
    | Reward and value | Gaussian regression | Gaussian regression | symexp two-hot, symlog inputs |
    | Hyperparameters | Per domain | Per domain | One set for all domains |


## Demo: DreamerV3 training curves

In lecture the instructor shows logged training runs of the official DreamerV3 code. Things to look
for:

- **Open-loop video predictions.** The logger shows real frames, the model's reconstruction, and an
  imagined continuation after the model stops receiving observations. Early in training the
  imagined frames blur and drift; later they stay sharp for many steps.
- **Scaling.** Larger world models (the paper studies roughly 12M to 400M parameters) and a higher
  replay ratio (more gradient updates per environment step) both improve data efficiency.
- **Losses.** The KL terms settle at the free-bits floor of 1 nat for long stretches, which is the
  clipping working as intended.


## Key equation

The \(\lambda\)-return mixes multi-step bootstrapped targets:

\[
    V^\lambda_t = r_t + \gamma \left[(1-\lambda)\, v(s_{t+1}) + \lambda\, V^\lambda_{t+1}\right],
    \qquad V^\lambda_H = v(s_H).
\]

The symlog transform and its inverse are

\[
    \operatorname{symlog}(x) = \operatorname{sign}(x)\ln(\lvert x\rvert + 1), \qquad
    \operatorname{symexp}(x) = \operatorname{sign}(x)\left(e^{\lvert x\rvert} - 1\right).
\]


## Code sketch

```python
def lambda_returns(rewards, values, gamma=0.99, lam=0.95):
    returns = [values[-1]]
    for t in reversed(range(len(rewards))):
        nxt = (1 - lam) * values[t + 1] + lam * returns[-1]
        returns.append(rewards[t] + gamma * nxt)
    return returns[::-1][:-1]
```

Behaviour learning in imagination, in outline:

```python
start = posterior_states(batch).detach()                # from world-model training
traj = [start]
for _ in range(H):                                     # imagine with the prior
    a = actor.sample(traj[-1])
    traj.append(rssm.img_step(traj[-1], a))
r, v = reward_head(traj), critic(traj)
ret = lambda_returns(r, v)
critic_loss = ((critic(traj[:-1]) - ret.detach()) ** 2).mean()
adv = (ret - v[:-1]).detach() / max(1.0, return_scale)  # DreamerV3-style normalisation
actor_loss = -(adv * actor.log_prob(traj[:-1], actions)).mean() - eta * actor.entropy().mean()
```


## Open source tools

- [DreamerV3 (official, JAX)](https://github.com/danijar/dreamerv3): community PyTorch ports also exist.


## Summary

- Dreamer trains an actor and critic entirely on trajectories imagined by an RSSM world model,
  starting from latent states inferred from real data. Acting is cheap and the critic sees beyond
  the imagination horizon.
- The critic regresses to \(\lambda\)-returns, which blend short and long bootstrapped targets.
- The actor is trained by backpropagating through the learned dynamics (DreamerV1, continuous
  actions) or by REINFORCE with an advantage and entropy bonus (DreamerV2 on Atari, DreamerV3).
- DreamerV2 introduced 32 × 32 categorical latents and KL balancing, and reached human-level Atari
  performance.
- DreamerV3 made gradients scale-free with symlog, two-hot value and reward heads, free bits, unimix
  and percentile return normalisation, so one hyperparameter set works across 150+ tasks, including
  collecting diamonds in Minecraft.


## Check your understanding

??? question "Why can Dreamer backpropagate value gradients through imagined trajectories?"
    Imagination happens inside a differentiable model, so the return of an imagined trajectory is a differentiable function of the policy's actions (for continuous actions).

??? question "What problem does the symlog transform address?"
    Rewards and observations vary in scale by orders of magnitude across domains. Symlog compresses large values so a single set of hyperparameters works everywhere.

??? question "Where do Dreamer's imagined trajectories start, and why there?"
    From posterior latent states computed on real replayed sequences. Starting from real states keeps imagination close to the data distribution, as in MBPO's branched rollouts.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** Compared with PlaNet's CEM planning, what is the main practical benefit of Dreamer's learned actor?

- A. It no longer needs a world model
- B. Choosing an action is a single network forward pass, and a learned critic accounts for rewards beyond the imagination horizon
- C. It never needs real environment data
- D. It removes the need for a reward model

??? success "Answer"
    **B.** Dreamer amortises planning into an actor and extends its horizon with a critic. It still
    needs a world model (A), real data (C) and a reward head (D).

**Q2.** During behaviour learning, Dreamer rolls the RSSM forward for \(H\) steps. Which distribution generates the stochastic latent at each imagined step?

- A. The posterior, using decoded images
- B. A standard normal
- C. The empirical replay buffer
- D. The prior \(p(z_\tau \mid h_\tau)\), with actions from the actor

??? success "Answer"
    **D.** There are no real observations during imagination, so the prior is used. Dreamer does
    not decode images during imagination (A).

**Q3.** What is the \(\lambda\)-return with \(\lambda = 0\)?

- A. The one-step TD target \(r_\tau + \gamma v(s_{\tau+1})\)
- B. The full Monte Carlo return with no bootstrapping
- C. Zero
- D. The average of all rewards in the trajectory

??? success "Answer"
    **A.** Setting \(\lambda = 0\) in \(V^\lambda_\tau = r_\tau + \gamma[(1-\lambda)v(s_{\tau+1}) + \lambda V^\lambda_{\tau+1}]\)
    leaves the one-step target. \(\lambda = 1\) gives the full imagined return plus a final bootstrap.

**Q4.** In DreamerV1, how does the actor receive gradients for continuous actions?

- A. From human demonstrations
- B. From a separate model-free critic trained on real data only
- C. By backpropagating the \(\lambda\)-return through the reward, value and learned dynamics networks to the reparameterised actions
- D. From the reconstruction loss of the decoder

??? success "Answer"
    **C.** Because imagined states are differentiable functions of actions, the value can be
    differentiated with respect to the actor's parameters through the frozen world model.

**Q5.** Why do DreamerV2 (on Atari) and DreamerV3 use REINFORCE-style actor gradients?

- A. REINFORCE has lower variance than any other estimator
- B. Discrete actions cannot be reparameterised, and long backpropagation chains through the model can be unstable
- C. The world model is not differentiable
- D. REINFORCE does not need a critic

??? success "Answer"
    **B.** Score-function gradients work for discrete actions and avoid differentiating through
    many model steps. REINFORCE typically has *higher* variance (A), which is why Dreamer subtracts
    the critic as a baseline (D). The world model is differentiable (C).

**Q6.** DreamerV2 represents the stochastic latent as 32 categorical variables with 32 classes each. What is one advantage claimed for this choice?

- A. Categoricals can represent multimodal, discontinuous outcomes that a single Gaussian cannot
- B. Categoricals need no gradient estimator
- C. Categoricals make the KL term always zero
- D. Categoricals remove the need for a deterministic state

??? success "Answer"
    **A.** A categorical can place probability on several distinct outcomes. Sampling still needs
    straight-through gradients (B), the KL is not zero (C), and the deterministic \(h_t\) is kept (D).

**Q7.** In KL balancing with \(\alpha = 0.8\), which part of the model is updated more strongly by the KL loss?

- A. The decoder
- B. The posterior (encoder), pulled towards the prior
- C. The prior (dynamics), pulled towards the posterior
- D. The actor

??? success "Answer"
    **C.** The term weighted by \(\alpha = 0.8\) has a stop-gradient on the posterior and so trains
    only the prior. The intent is to improve predictions rather than degrade the representation
    towards a poorly trained prior.

**Q8.** What does the "free bits" mechanism in DreamerV3 do?

- A. Gives the agent extra exploration bonus
- B. Stops the KL loss from producing gradients once it is already below 1 nat, so the representation is not compressed further
- C. Lets the decoder ignore some pixels
- D. Removes the KL term entirely

??? success "Answer"
    **B.** KL values below the threshold are clipped, so the model spends effort on prediction
    rather than squeezing an already-small KL further. The KL term still exists above the threshold
    (D).

**Q9.** A task has rewards around 1000 per step and another has rewards around 0.01. Which DreamerV3 component most directly makes the reward-prediction gradients similar in size for both?

- A. Free bits
- B. Unimix categoricals
- C. The \(\lambda\)-return
- D. Symlog/symexp two-hot reward prediction

??? success "Answer"
    **D.** Predicting rewards as a categorical over symexp-spaced bins with cross-entropy, on
    symlog-compressed scales, keeps gradients bounded regardless of reward magnitude. The other
    options address different problems.

**Q10.** DreamerV3 divides returns by \(\max(1, S)\), where \(S\) is the 5th–95th percentile range of returns. Why the \(\max(1, \cdot)\)?

- A. To scale down large returns while leaving small returns untouched, so noise in sparse-reward tasks is not amplified
- B. To ensure all returns are negative
- C. To make the entropy bonus zero
- D. To convert returns into probabilities

??? success "Answer"
    **A.** Dividing small returns by a small \(S\) would blow up noise; the threshold avoids that.
    Percentiles rather than min-max make the scale robust to outliers.


## Further reading

- [Hafner et al. (2019), *Dream to Control: Learning Behaviors by Latent Imagination*](https://arxiv.org/abs/1912.01603)
- [Hafner et al. (2020), *Mastering Atari with Discrete World Models* (DreamerV2)](https://arxiv.org/abs/2010.02193)
- [Hafner et al. (2023), *Mastering Diverse Domains through World Models* (DreamerV3)](https://arxiv.org/abs/2301.04104)
