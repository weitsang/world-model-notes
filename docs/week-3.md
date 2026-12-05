# Week 3: RL Primer and Learning Dynamics Models for Control

## Learning objectives

By the end of this week, you should be able to:

- State the MDP objective and the Bellman equation for \(V^\pi\) and \(Q^\pi\), and say what an actor and a critic each learn.
- Implement MPC with the cross-entropy method (CEM) on top of a learned dynamics model.
- Explain why probabilistic ensembles reduce model exploitation.
- Explain the MBPO argument for short branched rollouts and compounding model error.


## Scope and prerequisites

Week 2. No prior RL course is assumed; the primer at the start of the lecture covers what later
weeks need. From this week on we assume the agent observes a low-dimensional state (joint angles,
velocities) so that we can focus on dynamics and control; Week 4 returns to pixels.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | RL primer: MDPs, returns, value functions, Bellman equations, policy gradient and actor-critic |
| 10 min | Learning a one-step dynamics model from transitions |
| 20 min | Aleatoric versus epistemic uncertainty; probabilistic ensembles (PETS) |
| 20 min | Model-predictive control with CEM |
| 20 min | MBPO: branched rollouts and compounding model error |


## RL primer: MDPs, returns, value functions, Bellman equations, policy gradient and actor-critic

This primer gives the minimum RL that Weeks 3–5 build on. For a full treatment see Sutton and
Barto, Chapters 3, 4, 6 and 13.

### Objective

Recall the MDP \((\mathcal{S}, \mathcal{A}, P, R, \gamma)\) from Week 1. The **return** from time
\(t\) is \(G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}\). The agent seeks a policy \(\pi\) that
maximises \(J(\pi) = \mathbb{E}_\pi[G_0]\).

### Value functions

Value functions predict return:

\[
    V^\pi(s) = \mathbb{E}_\pi\left[G_t \mid s_t = s\right], \qquad
    Q^\pi(s, a) = \mathbb{E}_\pi\left[G_t \mid s_t = s, a_t = a\right].
\]

\(V^\pi(s)\) answers "how good is it to be here, if I follow \(\pi\)?" and \(Q^\pi(s, a)\) answers
"how good is it to take \(a\) here and then follow \(\pi\)?". They are related by
\(V^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}[Q^\pi(s, a)]\).

### Bellman equations

Splitting the return into the first reward plus the discounted rest, \(G_t = r_t + \gamma G_{t+1}\),
gives the recursive **Bellman expectation equations**:

\[
    V^\pi(s) = \mathbb{E}_{a \sim \pi,\, s' \sim P}\left[R(s, a) + \gamma V^\pi(s')\right], \qquad
    Q^\pi(s, a) = R(s, a) + \gamma\, \mathbb{E}_{s' \sim P,\, a' \sim \pi}\left[Q^\pi(s', a')\right].
\]

The optimal action value satisfies the **Bellman optimality equation**
\(Q^*(s, a) = R(s, a) + \gamma\, \mathbb{E}_{s'}[\max_{a'} Q^*(s', a')]\). Notice that the
transition \(P\) appears inside each expectation. Model-free methods estimate these expectations
from sampled real transitions; model-based methods can compute or sample them with a learned
\(\hat P\).

**Temporal-difference (TD) learning** turns the Bellman equation into an update. Given a sample
\((s, a, r, s')\), the **TD error** is

\[
    \delta = r + \gamma V(s') - V(s),
\]

and the critic moves \(V(s)\) towards the **bootstrapped target** \(r + \gamma V(s')\). Q-learning is
the same idea with \(\max_{a'} Q(s', a')\) in the target.

### Policy gradient

Instead of deriving a policy from values, we can parameterise \(\pi_\psi(a \mid s)\) directly and
ascend \(J\). The **policy gradient theorem** gives

\[
    \nabla_\psi J(\psi) = \mathbb{E}_{\pi_\psi}\left[\sum_t \nabla_\psi \log \pi_\psi(a_t \mid s_t)\, \big(G_t - b(s_t)\big)\right],
\]

where \(b(s_t)\) is any baseline that does not depend on \(a_t\). Intuitively: make actions that led
to above-baseline return more likely. Subtracting a good baseline, usually \(V(s_t)\), reduces
variance without introducing bias.

### Actor-critic in one picture

```text
      state s ──► Actor  π_ψ(a|s) ──► action a ──► environment ──► r, s'
         │                                                          │
         └────► Critic V_w(s) ◄── TD target  r + γ V_w(s') ◄────────┘
                    │
                    └── advantage  A = r + γ V_w(s') − V_w(s)  ──► scales the actor's update
```

- The **actor** learns *what to do*: the policy \(\pi_\psi\).
- The **critic** learns *how good things are*: \(V_w\) or \(Q_w\), by TD learning.
- The critic's TD error serves as the advantage estimate that weights the actor's policy gradient.

Soft Actor-Critic (SAC), which MBPO uses below, is an off-policy actor-critic for continuous
actions that also rewards policy entropy. Dreamer (Week 4) trains an actor and critic too, but on
imagined trajectories.


## Learning a one-step dynamics model from transitions

The simplest world model for a low-dimensional state is a neural network trained by supervised
learning on a replay buffer \(\mathcal{D} = \{(s_t, a_t, r_t, s_{t+1})\}\) of real transitions.
Two practical choices matter a lot.

1. **Predict the change in state.** Rather than \(s_{t+1}\) directly, predict
   \(\Delta_t = s_{t+1} - s_t\) and set \(\hat s_{t+1} = s_t + f_\theta(s_t, a_t)\). Over one time step
   most of the state is unchanged, so the residual is easier to learn.
2. **Normalise inputs and outputs** using the mean and standard deviation of the data, since joint
   angles, velocities and rewards live on very different scales.

A deterministic model minimises squared error. A **probabilistic** model outputs a Gaussian
\(\mathcal{N}(\mu_\theta(s, a), \Sigma_\theta(s, a))\) with diagonal covariance and minimises the
negative log-likelihood

\[
    \mathcal{L}(\theta) = \sum_{(s, a, s') \in \mathcal{D}}
    \left[\mu_\theta - \Delta\right]^\top \Sigma_\theta^{-1} \left[\mu_\theta - \Delta\right] + \log\det \Sigma_\theta .
\]

The model learns to predict large variance where the data is noisy and small variance where it is
predictable. The reward can be learned the same way or, for many control benchmarks, computed from
a known reward function of the state.

!!! warning "The core difficulty"
    Supervised training makes the model accurate *on the distribution of states in the buffer*. A
    planner or policy will then ask about states and actions the buffer never contained, and an
    over-confident model will happily predict that those unexplored actions are excellent. This is
    the model exploitation problem from Week 1, and the rest of this lecture is about controlling it.


## Aleatoric versus epistemic uncertainty; probabilistic ensembles (PETS)

There are two different reasons a model's prediction can be uncertain.

| | **Aleatoric** uncertainty | **Epistemic** uncertainty |
| --- | --- | --- |
| Source | Inherent randomness of the system (noise, unmodelled effects) | Lack of data: the model has not seen this region |
| Reduced by more data? | No | Yes |
| How to capture | Predict a distribution (e.g. a Gaussian with learned variance) | Represent uncertainty over the model itself (e.g. an ensemble) |

A single probabilistic network captures aleatoric uncertainty through \(\Sigma_\theta\). But its
variance estimate is itself only trustworthy where there is data. To capture epistemic uncertainty,
Chua et al.'s **PETS** (Probabilistic Ensembles with Trajectory Sampling, 2018) trains an
**ensemble** of \(B\) probabilistic networks (typically \(B = 5\)), each with a different random
initialisation and its own bootstrap resample of the data. In well-explored regions the members
agree; in unexplored regions they disagree, and that disagreement signals epistemic uncertainty.

**Trajectory sampling.** To predict the outcome of an action sequence, PETS propagates a set of
particles through the ensemble. Each particle samples its next state from one member's Gaussian.
In the "TS∞" variant a particle is assigned to one member for the whole trajectory; in "TS1" it is
reassigned at every step. The spread of particles reflects both kinds of uncertainty, and the
planner scores an action sequence by the *average* predicted return over particles. An action
sequence that only looks good under one lucky member scores poorly on average, which is what makes
ensembles resistant to exploitation.

With these ingredients PETS matched the asymptotic performance of strong model-free algorithms on
several MuJoCo benchmarks while using far fewer samples; on HalfCheetah the paper reports roughly 8
times fewer samples than SAC and 125 times fewer than PPO.


## Model-predictive control with CEM

PETS uses no policy network. It **plans** at every time step using **model-predictive control**
(MPC), also called receding-horizon control:

1. At state \(s_t\), search for the action sequence \(a_{t:t+H-1}\) that maximises predicted return
   over a short horizon \(H\) under the model.
2. Execute only the **first** action \(a_t\).
3. Observe the real \(s_{t+1}\) and repeat the search from there.

Replanning at every step means model errors far in the future matter less: the agent continually
corrects using real observations.

### The cross-entropy method (CEM)

CEM is a simple, gradient-free optimiser that works well for this search:

1. Keep a Gaussian over action sequences with mean \(m \in \mathbb{R}^{H \times |\mathcal{A}|}\) and
   standard deviation \(\sigma\).
2. Sample \(N\) candidate sequences, evaluate each with the model (averaging over particles).
3. Keep the top \(K\) **elite** sequences.
4. Refit \(m\) and \(\sigma\) to the elites, and repeat for a few iterations.
5. Return the first action of \(m\).

```text
iteration 1: wide Gaussian ──sample N──► evaluate in model ──keep top K──► refit
iteration 2: narrower Gaussian around good region ── ... ──► refit
...
execute mean[0], shift the plan by one step as a warm start for the next time step
```

CEM is embarrassingly parallel on a GPU and does not need the model to be differentiable. Its cost
is computation at decision time: \(N \times H \times \text{iterations} \times \text{particles}\)
model evaluations per real action. Week 5 shows how TD-MPC cuts \(H\) by adding a learned value
function at the end of the horizon.


## MBPO: branched rollouts and compounding model error

Planning at every step is expensive. The Dyna alternative is to use the model to **generate
synthetic data** for a model-free learner. The question is how long the model rollouts should be.

Janner et al.'s **MBPO** (Model-Based Policy Optimization, 2019) analyses this trade-off.

- **Long rollouts** from the initial state let the policy learn about long-term consequences, but
  model error compounds with every step, so later states are increasingly fictional.
- **Very short rollouts** stay accurate but add little information beyond the real data.

MBPO derives a bound on the gap between true return and model return that grows with both the
model error \(\epsilon_m\) and the rollout length \(k\). The bound itself is pessimistic, but it
motivates the recipe: **branch short rollouts of length \(k\) from real states** sampled from the
replay buffer.

```text
real trajectory:  s0 ─► s1 ─► s2 ─► s3 ─► s4 ─► ...
                        │           │
model branches:         └►ŝ ─►ŝ     └►ŝ ─►ŝ          (k = 2 steps each)
```

Because each branch starts from a real state, it never drifts far, yet together the branches cover
the whole state distribution the policy visits. The MBPO loop is:

1. Train an ensemble of probabilistic models on real data (as in PETS).
2. From many real states, roll out the current policy in the model for \(k\) steps (often \(k = 1\)
   to a few), adding the generated transitions to a model buffer.
3. Train SAC on (mostly) model-generated transitions, taking many gradient steps per real step.
4. Collect more real data with the policy, and repeat.

MBPO showed that this simple recipe matches the asymptotic performance of the best model-free
methods with much better sample efficiency, including on long-horizon tasks where earlier
model-based methods failed.

!!! tip "PETS and MBPO side by side"
    | | PETS | MBPO |
    | --- | --- | --- |
    | Uses the model to | Plan online (MPC with CEM) | Generate training data (Dyna-style) |
    | Policy network | None | SAC actor and critic |
    | Cost at decision time | High (search every step) | Low (one policy forward pass) |
    | Guard against model error | Ensemble + replanning | Ensemble + short branched rollouts |


## Key equation

The Bellman equation for the action value of a policy \(\pi\) is

\[
    Q^\pi(s, a) = \mathbb{E}\left[r_t + \gamma\, Q^\pi(s_{t+1}, a_{t+1}) \,\middle|\, s_t = s,\ a_t = a,\ a_{t+1} \sim \pi\right].
\]

An ensemble of \(B\) probabilistic models predicts

\[
    p_{\theta_b}(s_{t+1} \mid s_t, a_t) = \mathcal{N}\!\left(\mu_{\theta_b}(s_t, a_t), \Sigma_{\theta_b}(s_t, a_t)\right),
    \qquad b = 1, \dots, B.
\]

Each \(\Sigma_{\theta_b}\) captures aleatoric noise; disagreement between the \(\mu_{\theta_b}\)
captures epistemic uncertainty.


## Code sketch

```python
def cem_plan(model, state, horizon=12, iters=10, n=1000, k=100):
    mean, std = zeros(horizon, a_dim), ones(horizon, a_dim)
    for _ in range(iters):
        actions = mean + std * randn(n, horizon, a_dim)
        returns = model.predicted_returns(state, actions)   # averaged over ensemble particles
        elite = actions[returns.topk(k).indices]
        mean, std = elite.mean(0), elite.std(0)
    return mean[0]  # execute the first action, then replan
```

MBPO's data generation, in the same pseudocode style:

```python
for _ in range(rollouts_per_step):
    s = real_buffer.sample_states(batch)
    for _ in range(k):                                  # short branch
        a = policy.sample(s)
        member = randint(0, B, size=batch)              # random ensemble member per sample
        s_next, r = ensemble.sample(s, a, member)
        model_buffer.add(s, a, r, s_next)
        s = s_next
sac.update(model_buffer.sample(batch_size))
```


## Open source tools

- [MBRL-Lib](https://github.com/facebookresearch/mbrl-lib): PETS and MBPO implementations.
- [Gymnasium MuJoCo tasks](https://gymnasium.farama.org/environments/mujoco/): `HalfCheetah`, and `Pendulum` for CPU-friendly worked examples.


## Summary

- RL maximises expected discounted return. Value functions \(V^\pi, Q^\pi\) satisfy Bellman
  equations, which TD learning turns into updates. Policy gradients raise the probability of
  actions with positive advantage. An actor-critic pairs a policy (actor) with a learned value
  (critic).
- A one-step dynamics model is trained by supervised learning on real transitions, best as a
  probabilistic network that predicts state changes.
- Aleatoric uncertainty is noise in the world; epistemic uncertainty is lack of data. Ensembles of
  probabilistic models capture both, and averaging over them discourages exploitation (PETS).
- MPC with CEM plans by sampling action sequences, refitting to the elites, executing the first
  action, and replanning.
- MBPO uses the model to generate short rollouts branched from real states, limiting compounding
  error while greatly increasing the data available to SAC.


## Check your understanding

??? question "Why does CEM execute only the first planned action?"
    Replanning after every step corrects for model errors and new observations, which is the receding-horizon idea of model-predictive control.

??? question "Why does MBPO keep model rollouts short?"
    Model error compounds with rollout length; short rollouts branched from real states keep the generated data close to reality.

??? question "Would collecting much more data in the same region reduce aleatoric uncertainty?"
    No. Aleatoric uncertainty is inherent noise in the system. More data reduces epistemic uncertainty, the model's ignorance, but not the noise itself.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** What does \(Q^\pi(s, a)\) measure?

- A. The probability of taking action \(a\) in state \(s\)
- B. The immediate reward for taking \(a\) in \(s\)
- C. The expected return from taking \(a\) in \(s\) and following \(\pi\) afterwards
- D. The expected return from \(s\) under the optimal policy, regardless of \(a\)

??? success "Answer"
    **C.** \(Q^\pi\) is an expected *return*, not an immediate reward (B) or a probability (A), and it
    is defined for the specific policy \(\pi\) and first action \(a\), unlike \(V^*\) (D).

**Q2.** For a sample \((s, a, r, s')\), which expression is the TD error used to train a critic \(V\)?

- A. \(r - V(s)\)
- B. \(V(s') - V(s)\)
- C. \(r + \gamma V(s) - V(s')\)
- D. \(r + \gamma V(s') - V(s)\)

??? success "Answer"
    **D.** The bootstrapped target is \(r + \gamma V(s')\), and the TD error is the target minus the
    current estimate \(V(s)\). Option A ignores the future, B ignores the reward, and C swaps the
    roles of \(s\) and \(s'\).

**Q3.** In an actor-critic method, what does the actor learn?

- A. The policy that chooses actions
- B. The value of each state
- C. The transition model
- D. The reward function

??? success "Answer"
    **A.** The actor is the policy \(\pi_\psi(a \mid s)\). The critic learns values (B). Neither
    learns a transition model (C) or reward (D) in a model-free actor-critic.

**Q4.** Why do many learned dynamics models predict \(\Delta = s_{t+1} - s_t\) instead of \(s_{t+1}\)?

- A. It makes the model invariant to actions
- B. Over one time step the state changes little, so the residual is a simpler target to learn
- C. It removes the need for normalisation
- D. It guarantees the model is unbiased

??? success "Answer"
    **B.** Predicting the small change avoids having to reproduce the whole (mostly unchanged)
    state. It does not remove the action dependence (A), the need to normalise (C), or model bias (D).

**Q5.** A robot's sensor has random noise that does not shrink no matter how much data you collect. This is:

- A. Epistemic uncertainty
- B. Model exploitation
- C. Aleatoric uncertainty
- D. Compounding error

??? success "Answer"
    **C.** Irreducible noise in the system is aleatoric. Epistemic uncertainty (A) comes from lack of
    data and shrinks with more data.

**Q6.** In PETS, what signals epistemic uncertainty about the outcome of an action?

- A. Disagreement between the predictions of different ensemble members
- B. The learned variance of a single network
- C. The magnitude of the reward
- D. The number of CEM iterations

??? success "Answer"
    **A.** Members trained from different initialisations and bootstrap samples agree where data is
    plentiful and diverge where it is not. A single network's variance (B) captures aleatoric noise
    and is unreliable off-distribution.

**Q7.** Why does averaging predicted return over ensemble particles make a planner harder to exploit?

- A. It makes the model deterministic
- B. It increases the planning horizon automatically
- C. It removes the need for a reward function
- D. An action sequence that looks good only because one member is wrong gets a low average score

??? success "Answer"
    **D.** Exploits usually live where the model is wrong, and different members are wrong in
    different ways. Averaging penalises plans that rely on any one member's error.

**Q8.** In one step of MPC with CEM, which statement is correct?

- A. The whole optimised action sequence is executed before replanning
- B. CEM requires gradients of the model with respect to actions
- C. Only the first action of the optimised sequence is executed, then the planner runs again from the new real state
- D. The elite set is chosen at random

??? success "Answer"
    **C.** That is the receding-horizon principle. CEM is gradient-free (B), and elites are the
    top-\(K\) sequences by predicted return (D).

**Q9.** What is the main computational drawback of PETS-style MPC compared with an MBPO-trained policy?

- A. It needs far more real environment samples
- B. It must run an expensive search through the model at every real time step
- C. It cannot handle continuous actions
- D. It cannot use an ensemble

??? success "Answer"
    **B.** PETS spends its compute at decision time; MBPO spends it at training time and then acts
    with one policy forward pass. PETS is sample efficient (A), handles continuous actions (C) and
    uses ensembles (D).

**Q10.** MBPO branches short model rollouts of length \(k\) from states in the real replay buffer. What is the main reason for this design?

- A. Starting from real states and keeping \(k\) small limits how far compounding model error can drift the generated data from reality
- B. It removes the need to train SAC
- C. It guarantees that the model has zero error
- D. Long rollouts are impossible with neural network models

??? success "Answer"
    **A.** Error grows with rollout length, so short branches from real states keep synthetic data
    close to the true distribution while still covering it broadly. SAC is still trained (B), the
    model still has error (C), and long rollouts are possible but unreliable (D).


## Further reading

- [Chua et al. (2018), *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models* (PETS)](https://arxiv.org/abs/1805.12114)
- [Janner et al. (2019), *When to Trust Your Model: Model-Based Policy Optimization* (MBPO)](https://arxiv.org/abs/1906.08253)
- [Pineda et al. (2021), *MBRL-Lib: A Modular Library for Model-based Reinforcement Learning*](https://arxiv.org/abs/2104.10159)
- [Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed. (free online)](http://incompleteideas.net/book/the-book-2nd.html)
