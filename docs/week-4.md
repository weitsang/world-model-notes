# Week 4: Learning Behaviour in Imagination

## Learning objectives

By the end of this week, you should be able to:

- Trace the three processes of an agent that learns in imagination, and explain where each
  imagined trajectory starts and why. *(understand, analyse)*
- Compute a λ-return and explain how \(\lambda\) trades the bias of the critic against the variance
  of imagined rewards. *(apply, analyse)*
- Choose between backpropagating through the learned dynamics and the score-function estimator
  for training the actor, given the action space. *(evaluate)*
- Explain how symlog targets, two-hot value heads, free bits and KL balancing make the size of the
  gradients independent of the scale of the task. *(analyse)*

## Scope and prerequisites

Week 2 (the recurrent state-space model with its prior and posterior) and Week 3 (TD learning,
policy gradients, actor-critic, compounding error and branched rollouts).

## Before this week

??? question "In a recurrent state-space model, which distribution is sampled when imagining, and why?"
    The prior \(p_\theta(z_t \mid h_t)\), because the posterior requires the observation \(o_t\),
    which does not exist for an imagined step (Week 2).

??? question "Why are synthetic rollouts branched from real states and kept short?"
    Model error compounds with each step. Short branches from many real states keep every imagined
    state close to real data while covering the states the policy visits (Week 3).

## Imagined rollouts and λ-returns

### Why learn a policy rather than plan

An agent that plans with CEM at every step (Week 3) has two weaknesses. Every real action costs
thousands of imagined trajectories. And the planner sees only rewards within its horizon \(H\):
anything that pays off later is invisible to it.

An agent that **learns behaviour in imagination** keeps the learned latent model but replaces the
planner with an **actor** \(\pi_\psi\) and a **critic** \(v_\xi\), both trained entirely on
trajectories imagined by the model. Acting then costs one forward pass of the actor, and the
critic's value estimate accounts for rewards beyond the imagination horizon. This is the Dyna idea
of Week 1, carried out in a learned latent space.

![The agent acts, learns the world model from replayed experience, and learns behaviour from imagined trajectories.](assets/figures/w4-loop.svg)

The agent repeats three processes, which can run in parallel.

1. **Act.** Run the actor in the real environment. Each observation is encoded with the posterior
   to obtain the latent state on which the actor acts. Store the sequences in a replay buffer.
2. **Learn the model.** Sample sequences from the buffer and train the encoder, the recurrent
   state-space model, the decoder, a reward head and a **continuation head** (which predicts
   whether the episode continues) with the sequence ELBO of Week 2.
3. **Learn behaviour.** Take the posterior latent states computed on the sampled sequences as
   starting points, roll the model forward for \(H = 15\) steps using the prior and the actor's
   actions, and train the actor and critic on these imagined trajectories.

Two details of step 3 matter. Imagined trajectories start from **posterior states of real
sequences**, so every imagined trajectory begins on real data and stays within \(H\) model steps of
it, as with branched rollouts in Week 3; because the replayed sequences cover many states, so do
the starting points. And no images are decoded during imagination: each step is a few small
network evaluations in a compact latent space, so thousands of trajectories can be imagined in
parallel.

![From a latent state inferred from real data, the actor and the prior generate an imagined trajectory; rewards and values along it form the λ-returns.](assets/figures/w4-imagine.svg)

### Imagined trajectories

Write the latent state at imagination step \(\tau\) as \((h_\tau, z_\tau)\). From a start state taken
from real data, the agent generates

\[
    a_\tau \sim \pi_\psi(a_\tau \mid h_\tau, z_\tau), \qquad
    (h_{\tau+1}, z_{\tau+1}) \sim p_\theta(\,\cdot \mid h_\tau, z_\tau, a_\tau), \qquad
    \hat r_\tau = \hat r_\theta(h_\tau, z_\tau),
\]

for \(\tau = 0, \dots, H\).

### λ-returns: the critic's target

The critic \(v_\xi\) should predict the return of imagined trajectories, but only \(H\) imagined
rewards exist, so the target must bootstrap from the critic. There are two extreme choices.

- The **one-step target** \(\hat r_\tau + \gamma v_\xi(\cdot_{\tau+1})\) uses one imagined reward. It
  has low variance but inherits all of the critic's error.
- The **\(H\)-step target** sums all imagined rewards and bootstraps only at the end. The critic's
  error is discounted by \(\gamma^{H-\tau}\), but the target adds the noise of many imagined rewards.

The **λ-return** blends all \(n\)-step targets with a recursion:

\[
    V^\lambda_\tau = \hat r_\tau + \gamma \left[(1-\lambda)\, v_\xi(h_{\tau+1}, z_{\tau+1}) + \lambda\, V^\lambda_{\tau+1}\right],
    \qquad V^\lambda_H = v_\xi(h_H, z_H).
\]

With \(\lambda = 0\) it is the one-step target; with \(\lambda = 1\) it is the \(H\)-step target.
Intermediate values average many targets, which reduces both the critic's error and the reward
noise. A typical value is \(\lambda = 0.95\). Episode ends are handled by multiplying \(\gamma\) by the
continuation head's predicted probability that the episode continues.

!!! example "Worked example: a λ-return by hand"
    Let \(\gamma = 1\) and \(\lambda = 0.5\). At step \(\tau\) the imagined reward is 1, the critic's
    value of the next state is 10, and the λ-return already computed for the next state is 12. Then
    \(V^\lambda_\tau = 1 + [0.5 \times 10 + 0.5 \times 12] = 12\). With \(\lambda = 0\) the target would
    be 11, trusting the critic; with \(\lambda = 1\) it would be 13, trusting the longer imagined
    return.

The **critic loss** regresses \(v_\xi(h_\tau, z_\tau)\) towards \(\operatorname{sg}(V^\lambda_\tau)\), where
\(\operatorname{sg}\) is the stop-gradient operator: the target is treated as a constant. Without the
stop-gradient, the critic could lower its loss by changing the values that appear inside its own
target, instead of by fitting the returns.

??? note "Source: learning behaviour in imagination"
    D. Hafner, T. Lillicrap, J. Ba and M. Norouzi, "Dream to Control: Learning Behaviors by Latent
    Imagination", ICLR 2020, [arXiv:1912.01603](https://arxiv.org/abs/1912.01603). The agent
    (Dreamer) uses \(H = 15\) and \(\lambda = 0.95\) and learned 20 visual continuous-control tasks of the
    DeepMind Control Suite from pixels, exceeding prior model-based and model-free agents in data
    efficiency and final performance.

## Two ways to train the actor

The actor should choose actions that maximise \(V^\lambda\). Two gradient estimators are available.

**Backpropagation through the learned dynamics.** If actions are continuous and sampled with the
reparameterisation trick (Week 2), every imagined state is a differentiable function of earlier
actions. The actor loss is \(-\sum_\tau V^\lambda_\tau\), and its gradient is obtained by
backpropagating through the reward head, the critic **and the learned dynamics** back to the
actor's parameters \(\psi\). The model is frozen during this step: gradients pass through it but
update only \(\psi\). The estimate has low variance, and it is available only because the simulator
is a neural network; a real environment cannot be differentiated.

**The score-function (REINFORCE) estimator.** Discrete actions cannot be reparameterised, and long
chains of backpropagation through a learned model can be unstable. The policy gradient of Week 3
avoids differentiating through the model:

\[
    \mathcal{L}(\psi) = -\sum_\tau \operatorname{sg}\!\left(V^\lambda_\tau - v_\xi(h_\tau, z_\tau)\right) \log \pi_\psi(a_\tau \mid h_\tau, z_\tau)
    \;-\; \eta\, \mathrm{H}\!\left[\pi_\psi(\cdot \mid h_\tau, z_\tau)\right].
\]

The advantage \(V^\lambda_\tau - v_\xi\) says whether the imagined outcome was better than the critic
expected. The entropy bonus, weighted by \(\eta\), keeps the policy from becoming deterministic too
early, so that it keeps exploring.

| | Backpropagation through dynamics | Score-function estimator |
| --- | --- | --- |
| Actions | continuous, reparameterised | discrete or continuous |
| Needs a differentiable model | yes | no |
| Variance of the gradient | low | higher; reduced by the critic's baseline |
| Main risk | unstable gradients over long chains | slow learning when advantages are noisy |

## Losses that do not depend on the scale of the task

Most reinforcement learning algorithms need their hyperparameters retuned for each new domain.
The main reason is scale: rewards of 0.01 in one task and 1,000 in another produce gradients that
differ by five orders of magnitude, so a learning rate that suits one task is far too large or far
too small for the other. A set of changes makes the gradients independent of that scale, so that
one configuration works across domains.

### Symlog targets

The **symlog** transform compresses large magnitudes while leaving small values almost unchanged:

\[
    \operatorname{symlog}(x) = \operatorname{sign}(x)\ln(\lvert x\rvert + 1), \qquad
    \operatorname{symexp}(x) = \operatorname{sign}(x)\left(e^{\lvert x\rvert} - 1\right).
\]

Inputs to the encoder and targets of the decoder are passed through symlog, and predictions are
mapped back with symexp. A prediction that is 10% too low then produces a gradient of about the
same size whether the target is 100 or 10,000 (the runnable example below computes it).

### Two-hot value and reward heads

Squared-error regression of large returns still produces large gradients. Instead, the reward head
and the critic output a softmax over 255 **bins** whose positions are exponentially spaced
(\(\operatorname{symexp}\) of evenly spaced numbers), and are trained with cross-entropy against a
**two-hot** target: the probability mass is split between the two bins nearest to the target value,
in proportions chosen so that the expected value equals the target. The gradient of a
cross-entropy loss is bounded whatever the target's magnitude, and a distribution over bins can
also represent returns with more than one likely value.

!!! example "Worked example: a two-hot target"
    The bins nearest to the value 7.3 are 6.747 and 8.068. The weights are
    \(w = (8.068 - 7.3)/(8.068 - 6.747) = 0.581\) on 6.747 and \(0.419\) on 8.068, and
    \(0.581 \times 6.747 + 0.419 \times 8.068 = 7.3\).

### Discrete latents, KL balancing and free bits

The stochastic latent \(z_t\) can be a vector of **categorical** variables (for example 32 variables
with 32 classes each) instead of a Gaussian. Many dynamics are discontinuous: an enemy appears or
it does not. A categorical distribution can put probability on two distinct outcomes, whereas a
single Gaussian places its mass around one mean, and averaging two outcomes gives a state that
matches neither. Sampling a categorical is not differentiable, so the **straight-through
estimator** is used: the forward pass uses the one-hot sample, and the backward pass uses the
gradient of the softmax probabilities, as if the sample were the probabilities. A small fraction
(1%) of uniform probability is mixed into every categorical so that no probability is exactly zero,
which keeps KL terms and log-probabilities finite.

The KL term of the world-model loss, \(\mathrm{KL}(q \,\|\, p)\) between posterior and prior, has two
effects: it trains the **prior** towards the posterior (better predictions), and it pulls the
**posterior** towards the prior (a representation that discards what cannot be predicted). The
first effect is the one that matters most; the second, if strong, drags the representation towards
a prior that is still poorly trained. **KL balancing** computes the same KL twice with the
stop-gradient in different places and weights the two copies differently:

\[
    \mathcal{L}_{\mathrm{KL}} = w_{\text{dyn}}\, \mathrm{KL}\!\left(\operatorname{sg}(q) \,\|\, p\right) + w_{\text{rep}}\, \mathrm{KL}\!\left(q \,\|\, \operatorname{sg}(p)\right),
    \qquad w_{\text{dyn}} > w_{\text{rep}} .
\]

The first term trains only the prior and the second only the posterior. **Free bits** clip each KL
term below a threshold of 1 nat: below it, the term contributes no gradient. Once prior and
posterior agree to within 1 nat, the model is no longer pushed to compress further, and the
reconstruction and reward losses determine the representation.

### Return normalisation

The size of advantages also differs across tasks, so a fixed entropy weight \(\eta\) is too strong
in some tasks and too weak in others. Returns are divided by \(\max(1, S)\), where \(S\) is the range
between the 5th and 95th percentiles of recent returns (smoothed by a moving average). Large returns
are scaled down to a common range; returns already smaller than 1 are left unchanged, so that noise
is not amplified in tasks with sparse rewards.

!!! tip "One idea behind all five changes"
    Symlog targets, two-hot heads, free bits, KL balancing and return normalisation each keep the
    size of a gradient independent of the size of the rewards, observations or returns of the
    task. That is what lets one set of learning rates and loss weights work everywhere.

??? note "Source: discrete latents, KL balancing and fixed hyperparameters"
    D. Hafner, T. Lillicrap, M. Norouzi and J. Ba, "Mastering Atari with Discrete World Models",
    ICLR 2021, [arXiv:2010.02193](https://arxiv.org/abs/2010.02193), introduced 32 × 32 categorical
    latents and KL balancing (weight 0.8 on the prior-training term) and reported the first agent to
    reach human-level performance on the 55-game Atari benchmark by learning behaviours inside a
    separately trained world model. D. Hafner, J. Pasukonis, J. Ba and T. Lillicrap, "Mastering
    Diverse Domains through World Models", [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)
    (published in *Nature* in 2025 as "Mastering diverse control tasks through world models"),
    introduced symlog predictions, two-hot heads, free bits of 1 nat with a representation weight of
    0.1, 1% uniform mixing and percentile return normalisation. With one configuration across more
    than 150 tasks, the agent (DreamerV3) was the first to collect diamonds in Minecraft without
    human data or curricula.

## Runnable example: λ-returns and scale-free targets

The program below is runnable with NumPy alone:
[week4_lambda_returns.py](examples/week4_lambda_returns.py). Part 1 imagines 20,000 trajectories of
15 steps with noisy rewards (standard deviation 1) and a critic whose values are biased by \(+2\) and
noisy (standard deviation 3), and measures the error of the λ-return at step 0. Part 2 compares
gradients of squared error on raw and symlog-transformed targets, and Part 3 builds a two-hot target.

```python
--8<-- "week4_lambda_returns.py"
```

Output:

```text
1. Error of the target for step 0 (true value 86.6)
   lambda |   bias | std dev |  RMSE
     0.00 |   1.93 |    3.13 |  3.68
     0.50 |   1.94 |    2.07 |  2.84
     0.80 |   1.91 |    1.92 |  2.70
     0.95 |   1.80 |    3.00 |  3.50
     1.00 |   1.71 |    4.45 |  4.76

2. Gradient of a squared-error loss when the prediction is 10% too low
   target        1: raw gradient      -0.2, symlog gradient -0.103
   target      100: raw gradient     -20.0, symlog gradient -0.209
   target    10000: raw gradient   -2000.0, symlog gradient -0.211

3. Two-hot target for 7.3: weight 0.581 on bin 6.747, weight 0.419 on bin 8.068
   expected value of the two-hot target: 7.300
```

With \(\lambda = 0\) the target's spread comes from one noisy critic value; with \(\lambda = 1\) it comes
from the sum of 15 noisy rewards. Intermediate values average several critic values and several
rewards, and give the smallest error. The bias falls only slightly with \(\lambda\) because the
horizon is short: with \(\gamma = 0.99\), the final bootstrap is still weighted by
\(0.99^{15} \approx 0.86\). In Part 2 the raw gradient grows in proportion to the target, a factor of
10,000 between the first and last rows, while the symlog gradient stays near 0.2.

## Practice problems

??? question "Problem 1: choosing λ for a better critic"
    Change the critic noise in `week4_lambda_returns.py` from 3.0 to 0.5 and keep the reward noise
    at 1.0.

    1. Before running it, predict whether the best \(\lambda\) moves up or down, and explain why.
    2. Run it and report the best \(\lambda\).
    3. A training run uses \(\lambda = 0.95\) throughout. Explain why the best value might change during
       training, and describe a measurement that would show it.

??? question "Problem 2: a policy that exploits imagination"
    An agent learning in imagination reaches a high λ-return inside the model, but its real return
    stops improving. Open-loop video predictions logged during training show that imagined frames
    stay sharp for 5 steps and then drift.

    Give two explanations that are consistent with this evidence, one involving the imagination
    horizon and one involving model exploitation. For each, propose a change and a measurement that
    would confirm or rule it out.

## Summary

- An agent that learns in imagination repeats three processes: act and store experience, learn a
  latent world model from replay, and train an actor and critic on imagined latent trajectories.
- Imagined trajectories start from posterior states of real sequences and run for a short horizon
  with the prior; no images are decoded.
- The critic regresses to λ-returns, which blend one-step and multi-step bootstrapped targets and
  trade the critic's error against the noise of imagined rewards.
- The actor is trained by backpropagating through the learned dynamics (continuous actions) or by
  the score-function estimator with an advantage and an entropy bonus (any actions).
- Symlog targets, two-hot heads, free bits, KL balancing and return normalisation keep gradient
  sizes independent of the task's scale, so that one configuration works across domains.
  Categorical latents represent discontinuous outcomes.

## Check your understanding

??? question "Why can the actor's gradient be backpropagated through imagined trajectories?"
    Imagination happens inside a differentiable neural network. With reparameterised continuous
    actions, each imagined state, reward and value is a differentiable function of the actor's
    parameters.

??? question "What problem does the symlog transform address?"
    Rewards, observations and returns differ in scale by orders of magnitude across tasks, which
    makes gradient sizes differ by the same factor. Symlog compresses large magnitudes so that one
    learning rate works everywhere.

??? question "What does the free-bits threshold do once the KL between posterior and prior is below 1 nat?"
    It removes the KL term's gradient, so the model is not pushed to compress the representation
    further; the reconstruction and reward losses decide what the latent keeps.

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** An agent trains its actor on imagined trajectories that all start from posterior latent states of replayed real sequences. Why start there rather than from the episode's initial state?

- A. Posterior states carry no uncertainty, so imagined rewards are exact
- B. The prior cannot be evaluated at the first step of an episode
- C. Starting there lets the decoder render images for the actor to see
- D. Each one begins on real data, and the starts cover visited states

??? success "Answer"
    **D.** Starting from posterior states of replayed sequences keeps every imagined state within
    \(H\) model steps of real data, and the many sequences provide coverage, as with branched
    rollouts in Week 3.

    - A: Posterior states are inferred, not exact, and later imagined steps use the prior, which is
      uncertain.
    - B: The prior can be evaluated anywhere the deterministic state exists; this is not the reason.
    - C: No images are decoded during imagination; the actor acts on latent states.

**Q2.** With \(\gamma = 1\) and \(\lambda = 0.5\), an imagined step has reward 1, the critic's value of the next state is 10, and the λ-return of the next state is 12. What is the λ-return of this step?

- A. 11.0
- B. 12.0
- C. 13.0
- D. 7.0

??? success "Answer"
    **B.** \(V^\lambda = 1 + [0.5 \times 10 + 0.5 \times 12] = 12\).

    - A: This is the one-step target \(1 + 10\), which corresponds to \(\lambda = 0\).
    - C: This is \(1 + 12\), which corresponds to \(\lambda = 1\).
    - D: This keeps only the \(\lambda V^\lambda\) term, \(1 + 0.5 \times 12\), and drops the critic's
      weighted value.

**Q3.** In the runnable example, the λ-return with \(\lambda = 1\) has the largest error of the five settings. Which explanation fits the table?

- A. Its bias is the largest, because it relies most on the biased critic
- B. Its spread is the largest, because it adds up 15 noisy imagined rewards
- C. It ignores the imagined rewards, so it has no information about the task
- D. Its spread comes from averaging many noisy critic values along the way

??? success "Answer"
    **B.** The table shows the smallest bias but the largest standard deviation at \(\lambda = 1\).
    The target sums all 15 noisy rewards and uses only one critic value, at the end.

    - A: The bias is smallest at \(\lambda = 1\), because the critic's value enters only once,
      discounted by \(0.99^{15}\).
    - C: \(\lambda = 1\) uses every imagined reward; it is \(\lambda = 0\) that uses only one.
    - D: Averaging many critic values happens at intermediate \(\lambda\), and averaging reduces
      spread rather than causing it.

**Q4.** An agent that learns in imagination is applied to a game with 18 discrete joystick actions. Which actor gradient fits best?

- A. Backpropagation through the dynamics, since the model is differentiable
- B. Backpropagation through decoded frames, since pixels carry the most detail
- C. Neither, since discrete actions require a tree search instead of an actor
- D. The score-function estimator with an advantage, since samples are discrete

??? success "Answer"
    **D.** A discrete sample cannot be written as a differentiable function of the policy's
    parameters, so the gradient path through the dynamics is broken at each action. The
    score-function estimator needs only \(\log \pi_\psi(a \mid \cdot)\).

    - A: The model is differentiable, but the sampled discrete action is not, so no gradient flows
      from later states back to the actor.
    - B: Decoding frames does not help; the break in the gradient path is at the discrete action.
    - C: Tree search is one option (Week 5), but an actor trained with the score-function estimator
      handles discrete actions well.

**Q5.** The critic loss regresses \(v_\xi\) towards \(\operatorname{sg}(V^\lambda_\tau)\). What would go wrong without the stop-gradient?

- A. The loss would use too much memory to store the full imagined trajectory
- B. The λ-return would not be differentiable, so training would raise an error
- C. The critic could cut its loss by moving its target, not by fitting returns
- D. The actor would stop receiving any gradient from the imagined rewards

??? success "Answer"
    **C.** \(V^\lambda\) contains critic values. If gradients flowed into them, the critic could
    reduce the loss by changing the target as well as the prediction, which does not make it
    predict returns better.

    - A: Memory use is not the purpose of the stop-gradient; it changes which parameters receive
      gradients.
    - B: The λ-return is differentiable in the critic's values; the stop-gradient is a deliberate
      choice, not a necessity.
    - D: The critic loss does not train the actor, so removing the stop-gradient here would not
      cut the actor off.

**Q6.** One configuration is used on a task whose rewards are about 0.01 and on a task whose rewards are about 1,000. Without symlog or two-hot targets, what goes wrong?

- A. The second task's gradients are about \(10^5\) times larger, so no rate suits both
- B. The second task's rewards overflow 32-bit numbers, so training produces NaN values
- C. The first task's rewards are too small for a neural network to represent
- D. The critic cannot be trained on the first task, since its returns are near zero

??? success "Answer"
    **A.** A squared-error gradient is proportional to the error, which scales with the target.
    A learning rate that is stable on the second task is negligibly small on the first, and the
    reverse diverges.

    - B: Values near 1,000 are far from overflowing; the problem is gradient size, not numerical
      range.
    - C: Networks represent small numbers easily; the issue is the relative size of the updates.
    - D: Small returns can be learned; they would simply be learned very slowly with a learning
      rate tuned for large returns.

**Q7.** A critic predicts a softmax over exponentially spaced bins and is trained with cross-entropy against a two-hot target. What is the main advantage over squared-error regression on the return?

- A. The predicted value becomes exact, since each target lands on a bin
- B. The critic no longer needs a target network or a stop-gradient
- C. The gradient's size no longer grows with the size of the return
- D. The number of parameters in the critic's output layer is reduced

??? success "Answer"
    **C.** Cross-entropy gradients are bounded by the difference of two probability vectors,
    whatever value the bins represent. Squared-error gradients grow with the target.

    - A: Most targets fall between bins; the two-hot weights make the expected value match, but the
      prediction is still learned.
    - B: The target is still a bootstrapped λ-return and still needs the stop-gradient.
    - D: An output layer with 255 bins has more parameters than a single regression output.

**Q8.** During training, the KL between posterior and prior settles at about 0.8 nats, below the free-bits threshold of 1 nat. What does the free-bits rule do?

- A. It removes the KL gradient, so reconstruction and reward shape the latent
- B. It increases the KL weight, so the KL is pushed down towards zero faster
- C. It stops all world-model training until the KL rises above 1 nat
- D. It resets the prior's parameters so that the KL rises above the threshold

??? success "Answer"
    **A.** Below the threshold the KL term is clipped and contributes no gradient. The model is no
    longer pushed to compress the latent further.

    - B: Free bits do the opposite: they stop pushing once the KL is small.
    - C: Only the KL term stops contributing; reconstruction and reward losses still train the
      model.
    - D: Nothing is reset; the threshold only changes the gradient of the KL term.

**Q9.** KL balancing weights the term that trains the prior more heavily than the term that trains the posterior. What is the reason?

- A. The posterior has more parameters, so it needs a smaller learning signal
- B. The prior is used only during training, so its accuracy matters less
- C. The two terms compute different quantities, so they need different scales
- D. It improves the prior without pulling the posterior to a weak prior

??? success "Answer"
    **D.** The main purpose of the KL is to make the prior predict what the posterior infers. A
    strong pull on the posterior would degrade the representation towards a prior that is still
    poorly trained.

    - A: The weights reflect which effect is wanted, not parameter counts.
    - B: The prior is used for every imagined step, so its accuracy matters a great deal.
    - C: Both terms compute the same KL value; they differ only in where the stop-gradient is
      placed.

**Q10.** In a game, a door either opens or stays shut after an action, with equal probability. Why might a categorical latent predict this better than a single Gaussian latent?

- A. Categorical latents have more dimensions than Gaussian latents
- B. Categorical latents are trained without any KL term at all
- C. A categorical can give weight to two distinct outcomes at once
- D. A Gaussian cannot be sampled during an imagined rollout

??? success "Answer"
    **C.** The two outcomes are separate modes. A categorical distribution can put half its
    probability on each, while a single Gaussian centres its mass between them, on a half-open
    door that never occurs.

    - A: The number of dimensions is a design choice for either kind of latent; it is not what
      captures two modes.
    - B: Categorical latents are trained with the same KL between posterior and prior.
    - D: Gaussian latents are sampled with the reparameterisation trick during imagination.

## Open source tools

- [DreamerV3 (official, JAX)](https://github.com/danijar/dreamerv3): the reference implementation
  of the agent described in the source boxes; logs include open-loop video predictions, which show
  imagined frames after the model stops receiving observations.

## Further reading

- [Hafner et al. (2020), *Dream to Control: Learning Behaviors by Latent Imagination*](https://arxiv.org/abs/1912.01603)
- [Hafner et al. (2021), *Mastering Atari with Discrete World Models*](https://arxiv.org/abs/2010.02193)
- [Hafner et al. (2023), *Mastering Diverse Domains through World Models*](https://arxiv.org/abs/2301.04104)
