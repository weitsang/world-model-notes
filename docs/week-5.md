# Week 5: Predicting Only What Decisions Need

## Learning objectives

By the end of this week, you should be able to:

- Explain value equivalence and argue when a model that does not reconstruct observations is
  preferable to one that does. *(understand, evaluate)*
- Trace one simulation of tree search over a learned model (selection, expansion and backup) and
  compute a pUCT score. *(apply)*
- Explain how search and learning improve each other when visit counts become policy targets.
  *(analyse)*
- Design a planner for continuous actions that uses a learned latent model with a terminal value,
  and justify each loss used to train it. *(evaluate, create)*

## Scope and prerequisites

Weeks 3 and 4 (value functions, TD learning, MPC with CEM, learning in imagination), and game-tree
search at the level of a first AI course (minimax, expanding a game tree).

## Before this week

??? question "How does the critic's value at the end of an imagined trajectory help an agent that learns in imagination?"
    It summarises the rewards beyond the imagination horizon, so the actor is trained to account
    for consequences after the last imagined step (Week 4).

??? question "What is the main computational cost of MPC with CEM?"
    At every real step it evaluates many candidate action sequences in the model:
    \(N \times H \times\) (iterations) \(\times\) (particles) model evaluations per action (Week 3).

## Value equivalence

Every model so far has been trained, at least partly, to **reconstruct observations**: the vision
module of Week 1, the decoder of the latent models in Weeks 2 and 4. Reconstruction is a rich
learning signal, but it makes the model spend capacity on everything in the image. In an Atari game
that includes background textures, the digits of the score and decorative animations, none of which
changes the best action.

The alternative is a model that predicts **only the quantities decisions need**: rewards, values and
good actions. Two models are **value-equivalent** if, for the policies and value functions of
interest, they produce the same Bellman backups (the same predicted reward plus discounted next
value) as the real environment, even when their internal states look nothing like the real state.
A value-equivalent model can be wrong about pixels while being right for decisions.

!!! example "Worked example: what a chess player tracks"
    A strong chess player's internal model does not track the grain of the board, the lighting or
    the exact position of a piece within its square. It tracks which squares are attacked and how
    good a position is. Two boards that differ only in lighting are the same state for this model,
    and planning with it is unaffected; a model that reconstructs photographs of the board would
    spend most of its capacity on the lighting.

The trade-off is the learning signal. Without reconstruction, the model learns only from rewards,
values and policies. When rewards are sparse, these signals are weak, and the latent state may
learn little at all. The remedy, developed in the last section, is a **self-supervised consistency
loss** that supplies a dense signal without returning to pixels.

??? note "Source: value equivalence"
    C. Grimm, A. Barreto, S. Singh and D. Silver, "The Value Equivalence Principle for Model-Based
    Reinforcement Learning", NeurIPS 2020, [arXiv:2011.03506](https://arxiv.org/abs/2011.03506).

## Tree search over a learned model

### Three learned functions

A model for tree search can be built from three functions, none of which reconstructs an
observation.

| Function | Signature | Role |
| --- | --- | --- |
| Encoder \(e_\phi\) | \(z^0 = e_\phi(o_{t-m}, \dots, o_t)\) | encode recent observations into a latent state |
| Dynamics \(d_\theta\) | \(\hat r^k, z^k = d_\theta(z^{k-1}, a^k)\) | predict the reward and the next latent state for an action |
| Prediction head | \(\rho^k, v^k = f_\theta(z^k)\) | predict a **policy prior** \(\rho^k\) (a probability for each action) and a value |

The superscript \(k\) counts steps inside the model, starting from the real time \(t\).

**Training.** From a real trajectory, encode the observations up to time \(t\), then unroll the
dynamics for \(U\) steps (typically 5) using the **actions actually taken**. At each unrolled step
\(k\), match three targets that exist only for the real action sequence:

- the **observed reward** at time \(t + k\);
- a **value target**: an \(n\)-step bootstrapped return from the real trajectory (or the final
  game outcome in board games);
- a **search policy target** \(\nu_{t+k}\): the distribution of visits that the tree search
  produced when the agent acted at that time (explained below).

\[
    \mathcal{L} = \sum_{k=0}^{U}
      \ell^r\!\left(r_{t+k}, \hat r^k\right) + \ell^v\!\left(G_{t+k}, v^k\right) + \ell^p\!\left(\nu_{t+k}, \rho^k\right).
\]

Because the targets are rewards, values and policies, the learned model is value-equivalent by
construction: the latent \(z^k\) is shaped only by what these predictions need.

### One simulation

At each real step the agent builds a search tree whose nodes are latent states. Each edge (a node
and an action \(a\)) stores a visit count \(N(a)\), a mean value \(\bar Q(a)\) of the returns backed up
through it, the prior \(\rho(a)\) from the prediction head, and the predicted reward. One
**simulation** has three phases.

![One simulation: selection by pUCT down to a leaf, expansion with one model call, and backup of the return.](assets/figures/w5-mcts.svg)

1. **Selection.** From the root, repeatedly choose the action with the highest **pUCT** score
   \[
       \bar Q(a) + c\, \rho(a)\, \frac{\sqrt{\sum_b N(b)}}{1 + N(a)},
   \]
   until reaching an edge that has not been expanded. The first term favours actions that have
   done well; the second is large for actions that the prior likes but that have been tried rarely,
   and it shrinks as an action's visit count grows.
2. **Expansion.** Call the dynamics \(d_\theta\) once to obtain the reward and the new latent state,
   and the prediction head to obtain its prior and value \(v\). No rollout to the end of the game is
   needed: \(v\) stands in for the rest of the episode.
3. **Backup.** Walk back up the path, computing the return \(G = \hat r + \gamma G\) at each edge
   (starting from \(G = v\)), and update each edge's \(N\) and \(\bar Q\).

In practice \(\bar Q\) is rescaled to \([0, 1]\) using the smallest and largest values seen in the
tree, so that the balance between the two terms of the pUCT score does not depend on the scale of
the task's rewards (the same concern as in Week 4).

!!! example "Worked example: a pUCT choice"
    Take \(c = 1\). Action X has \(\bar Q = 0.5\), \(N = 10\), \(\rho = 0.2\); action Y has \(\bar Q = 0.4\),
    \(N = 1\), \(\rho = 0.6\). The total visit count is 11 and \(\sqrt{11} \approx 3.32\). The score of X
    is \(0.5 + 0.2 \times 3.32 / 11 \approx 0.56\), and the score of Y is
    \(0.4 + 0.6 \times 3.32 / 2 \approx 1.40\). Selection chooses Y: its mean value is slightly lower,
    but it is preferred by the prior and has been tried only once.

### Search and learning improve each other

After a fixed number of simulations, the agent acts by sampling from the **visit counts** at the
root. The visit distribution is better than the prior that guided the search, because the search
has looked ahead with the model. Training the prior towards the visit distribution (the target
\(\nu\) above) therefore improves the prior, and a better prior makes the next search more efficient.
Search acts as a **policy improvement** operator, and learning distils its result into the network.

!!! warning "Value equivalence limits how far the model can be trusted"
    The latent states are trained only through rewards, values and policies over \(U\) unrolled
    steps. Nothing guarantees that latent states deeper in the tree, reached by more than \(U\)
    model steps, remain meaningful.

??? note "Source: tree search over a learned model"
    J. Schrittwieser et al., "Mastering Atari, Go, Chess and Shogi by Planning with a Learned
    Model", *Nature* 588, 2020, [arXiv:1911.08265](https://arxiv.org/abs/1911.08265). The agent
    (MuZero) extends an earlier agent that used tree search with the known rules of the game to the
    case where the rules are learned. It matched that agent's superhuman performance in Go, chess
    and shogi without being given the rules, set a new state of the art on 57 Atari games, and used
    800 simulations per move in board games and 50 in Atari, with \(U = 5\).

## Latent planning with a terminal value

### A consistency loss for a dense learning signal

A value-equivalent model trained on rewards alone learns slowly when rewards are rare. A
**consistency loss** restores a dense signal without reconstruction: the latent state predicted by
the dynamics after \(k\) steps should match the encoding of the real observation at time \(t + k\),

\[
    \mathcal{L}_{\text{cons}} = \sum_{k=1}^{U} \left\lVert d_\theta\!\left(z^{k-1}, a_{t+k-1}\right) - \operatorname{sg}\!\left(\bar e(o_{t+k})\right) \right\rVert^2 ,
\]

where \(\bar e\) is a **target encoder**: a copy of the encoder whose parameters follow the online
encoder slowly (an exponential moving average), with no gradient flowing into it. The slowly moving
target keeps the dynamics from chasing its own moving predictions; and because the target is not
optimised by this loss, the encoder cannot satisfy it trivially by mapping every observation to the
same latent. Week 7 studies this risk, called collapse, in detail.

??? note "Source: consistency losses for sample-efficient search"
    W. Ye, S. Liu, T. Kurutach, P. Abbeel and Y. Gao, "Mastering Atari Games with Limited Data",
    NeurIPS 2021, [arXiv:2111.00210](https://arxiv.org/abs/2111.00210). The agent (EfficientZero)
    adds a self-supervised consistency loss, a prediction of cumulative reward ("value prefix") and
    a correction of stale value targets to tree search over a learned model, and reports 194.3% mean
    and 109.0% median human-normalised score on the Atari 100k benchmark (about two hours of play
    per game).

### Planning continuous actions

Tree search branches over a small set of discrete actions. A robot's joint torques are continuous,
so they cannot be enumerated. For continuous control, the two lessons of this week (plan in a
latent space trained without reconstruction; use a learned value to see beyond the horizon) are
combined with sampling-based MPC from Week 3.

The model has five learned parts: an encoder \(z = e_\phi(s)\), latent dynamics
\(z' = d_\theta(z, a)\), a reward head \(\hat r_\theta(z, a)\), an action-value head \(Q_\theta(z, a)\), and
a policy prior \(\pi_\psi(z)\). It is trained on short unrolled sequences with three losses: the
consistency loss above, a reward loss, and a TD loss for \(Q_\theta\) as in a model-free actor-critic.

At each real step, a sampling planner evaluates candidate action sequences of length \(H\) by

\[
    \hat J(a_{t:t+H}) = \sum_{h=0}^{H-1} \gamma^h\, \hat r_\theta(z_{t+h}, a_{t+h}) + \gamma^H Q_\theta(z_{t+H}, a_{t+H}).
\]

The **terminal value** \(Q_\theta\) is what makes a short horizon sufficient: the planner looks only
\(H\) steps ahead, where the model is accurate and the search is cheap, and \(Q_\theta\) summarises
everything after. The policy prior \(\pi_\psi\) contributes some of the candidate sequences, so the
search starts from good guesses. The planner is usually **MPPI** (model-predictive path integral),
a variant of CEM that refits the sampling distribution with a softmax-weighted average of all
candidates instead of a hard selection of elites.

!!! example "Worked example: why the terminal value matters"
    A reaching task gives reward only when the hand touches a target, about 60 steps away. A
    planner with \(H = 5\) and no terminal value sees zero predicted reward for every candidate and
    cannot rank them. With a terminal value trained by TD learning, \(Q_\theta\) at the end of each
    candidate is higher for candidates that leave the hand closer to the target, so the planner
    ranks them correctly with the same short horizon.

??? note "Source: latent MPC with a terminal value"
    N. Hansen, X. Wang and H. Su, "Temporal Difference Learning for Model Predictive Control",
    ICML 2022, [arXiv:2203.04955](https://arxiv.org/abs/2203.04955) (TD-MPC); N. Hansen, H. Su and
    X. Wang, "TD-MPC2: Scalable, Robust World Models for Continuous Control", ICLR 2024,
    [arXiv:2310.16828](https://arxiv.org/abs/2310.16828). TD-MPC2 normalises latents by splitting
    them into groups and applying a softmax to each, uses two-hot reward and value heads as in
    Week 4, and is evaluated with one configuration on 104 tasks; a single 317M-parameter agent
    performs 80 tasks across several domains and robot bodies.

### Three agents compared

| | Learning in imagination (Week 4) | Tree search over a learned model | Latent MPC with a terminal value |
| --- | --- | --- | --- |
| Model trained to | reconstruct observations, predict reward and continuation | predict reward, value and policy (plus consistency) | consistency, reward and value |
| Decoder | yes | no | no |
| How actions are chosen | actor network trained in imagination | tree search at every step | sampling planner at every step |
| Actions | discrete or continuous | discrete | continuous |
| Beyond the horizon | critic inside λ-returns | leaf values in the tree | terminal \(Q_\theta\) |
| Computation at decision time | low | high | medium |

All three combine a learned model with a learned value function. They differ in whether the model
reconstructs observations, and in whether the policy is **amortised** into a network or computed by
**search** at decision time.

## Runnable example: search with a poor prior

The program below is runnable with NumPy alone: [week5_mcts.py](examples/week5_mcts.py). An agent
walks along a line from 0 to a goal at 8 with actions \(+1\), \(+2\) and \(-1\); each step costs 1 and
reaching the goal gives \(+10\). The policy prior deliberately prefers \(+1\) (probability 0.6),
although \(+2\) is best. The search runs with a value estimate at the leaves, and again with zero at
the leaves.

```python
--8<-- "week5_mcts.py"
```

Output:

```text
value estimate at leaves: share of root visits for actions (+1, +2, -1)
    10 simulations: [0.3 0.7 0. ]
    50 simulations: [0.16 0.82 0.02]
   200 simulations: [0.1  0.88 0.02]
zero value at leaves: share of root visits for actions (+1, +2, -1)
    10 simulations: [0.4 0.3 0.3]
    50 simulations: [0.36 0.32 0.32]
   200 simulations: [0.1 0.8 0.1]
```

With a value estimate at the leaves, 10 simulations already put most visits on \(+2\), overriding
the prior. With zero at the leaves, every shallow path looks the same (each step costs 1), so the
visits follow the prior and the exploration term until the tree is deep enough to reach the goal,
which takes about 200 simulations here. Training the prior towards the visit distribution would
move it from \(+1\) towards \(+2\).

## Practice problems

??? question "Problem 1: a value estimate that is wrong"
    Replace the value function in `week5_mcts.py` with one that is too optimistic about states left
    of the start (for example, add 5 to the value of every negative position).

    1. Predict how the root visit distribution changes for 10 and 200 simulations.
    2. Run it and explain the result in terms of selection and backup.
    3. Explain why the agent's own training data would eventually correct this error, and which of
       the three training targets would do so.

??? question "Problem 2: choosing an agent for a task"
    Three tasks: (a) a board game with 50 legal moves and a fast computer at decision time; (b) a
    seven-joint robot arm controlled at 50 Hz; (c) a visual navigation task where a human operator
    must inspect what the agent expects to see.

    For each task, choose among learning in imagination, tree search over a learned model, and
    latent MPC with a terminal value. Justify each choice with one property of the task and one
    property of the method, and name the main risk of your choice.

## Summary

- A value-equivalent model only needs to be right about what decisions need (rewards, values,
  policies), so it can skip reconstructing observations. The cost is a weaker learning signal when
  rewards are sparse.
- Tree search over a learned model uses an encoder, latent dynamics and a prediction head trained by
  unrolling on real trajectories against reward, value and search-policy targets.
- Each simulation selects by pUCT, expands with one model call, and backs up the return using the
  predicted value instead of a rollout. Visit counts improve on the prior and become its training
  target.
- A consistency loss against a slowly updated target encoder gives a dense learning signal without
  reconstruction.
- For continuous actions, a sampling planner over a short horizon with a learned terminal value
  plans in latent space; the terminal value carries the long-term information.

## Check your understanding

??? question "What is the main advantage of a value-equivalent model over a reconstructing one?"
    It spends its capacity only on what affects rewards, values and good actions, rather than on
    every detail of the observation.

??? question "Why can tree search over a learned model stop at a leaf instead of simulating to the end of the game?"
    The prediction head gives a value estimate at the leaf, which stands in for the return of the
    rest of the game.

??? question "Why does latent MPC use a learned value at the end of its planning horizon?"
    It lets a short, cheap and accurate horizon account for rewards beyond the horizon.

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** Two models are learned for a video game with a busy animated background. Model X reconstructs frames almost perfectly but blurs the small ball. Model Y produces no images but predicts rewards and values accurately. Which is more useful for choosing actions?

- A. X, because a reconstructed frame contains more information than a value
- B. Y, because it predicts what decisions depend on accurately
- C. Neither, because a planner needs both pixel predictions and rewards
- D. X, because a planner must simulate observations to look ahead

??? success "Answer"
    **B.** Decisions depend on rewards and values. Y gets them right; X spends its capacity on the
    background and blurs the one object that matters.

    - A: More information in the frame is not more useful information; the ball is the relevant
      detail, and X loses it.
    - C: A value-equivalent model plans without pixels; tree search needs only latent states,
      rewards, values and priors.
    - D: Looking ahead requires predicting latent states and rewards, not observations.

**Q2.** An agent whose model is trained only on reward, value and policy targets learns very slowly in a game where a reward arrives once every few thousand steps. Which explanation and remedy fit best?

- A. The search tree is too shallow; run more simulations per move
- B. The latent gets little learning signal; add a consistency loss
- C. The policy prior is too confident; add an entropy bonus to the prior
- D. The discount factor is too small; raise it closer to one

??? success "Answer"
    **B.** With rare rewards, the targets that shape the latent are mostly uninformative. Matching
    predicted latents to encodings of real future observations gives a signal at every step without
    reconstruction.

    - A: More simulations search a poor model more thoroughly; they do not make the latent learn
      faster.
    - C: Prior confidence affects exploration in the search, not the amount of signal reaching the
      latent.
    - D: The discount affects how far ahead values look, but it cannot create signal where rewards
      are absent.

**Q3.** With \(c = 1\), action X has \(\bar Q = 0.5\), \(N = 10\), \(\rho = 0.2\) and action Y has \(\bar Q = 0.4\), \(N = 1\), \(\rho = 0.6\). Which does pUCT select, and why?

- A. Y, because a high prior and few visits give it a large bonus
- B. X, because its mean value is the higher of the two actions
- C. X, because it has been visited more and is therefore more reliable
- D. Neither, because the two scores come out exactly equal here

??? success "Answer"
    **A.** X scores \(0.5 + 0.2 \times \sqrt{11}/11 \approx 0.56\); Y scores
    \(0.4 + 0.6 \times \sqrt{11}/2 \approx 1.40\).

    - B: The mean value is only the first term; the exploration term dominates here.
    - C: A high visit count shrinks X's exploration bonus; pUCT does not reward visit counts
      directly.
    - D: The scores are 0.56 and 1.40, so they are not equal.

**Q4.** A game lasts 200 moves, and the search runs 50 simulations per move. How can the search judge positions without playing to the end of the game?

- A. A predicted value at each leaf stands in for the rest of the game
- B. The dynamics function is unrolled to the end of the game at each leaf
- C. The visit counts at the root estimate the final outcome directly
- D. The reward predicted at the leaf already includes all later rewards

??? success "Answer"
    **A.** At expansion the prediction head returns \(v\), an estimate of the return from that state,
    which is backed up in place of a rollout.

    - B: Unrolling to the end at every leaf would cost far more than 50 model calls, and would
      compound error over many steps.
    - C: Visit counts express which actions the search preferred; they are not an outcome estimate.
    - D: The reward head predicts the immediate reward of one transition, not the sum of all later
      rewards.

**Q5.** During training the model is unrolled for five steps using the actions that the agent actually took. Why those actions, rather than actions sampled from the current prior?

- A. Sampled actions would make the latent states too different from each other
- B. Using recorded actions avoids running the expensive tree search again
- C. The prior is not trained yet, so its actions would be close to random
- D. Rewards and returns to match are known only for the actions actually taken

??? success "Answer"
    **D.** The targets (observed rewards, bootstrapped returns, search policies) come from the real
    trajectory, so they exist only for the action sequence that produced it.

    - A: Diversity of latent states is not the concern; the issue is whether a target exists.
    - B: Training does not run the search either way; the search policy targets were recorded when
      the agent acted.
    - C: Even with a perfect prior, sampled actions would lack observed outcomes to train against.

**Q6.** In the runnable example with zero value at the leaves, the root visits after 50 simulations are spread almost evenly. What is the best explanation?

- A. The prior is too weak to influence the search with so few simulations
- B. Shallow paths cannot reach the goal, so each looks equally costly
- C. The exploration constant is too small for the search to try all actions
- D. Zero values make the dynamics function return the same next state

??? success "Answer"
    **B.** Every step costs 1 until the goal is reached. Without a value estimate, paths that stop
    short of the goal all have similar returns, so nothing distinguishes the actions until the tree
    reaches the goal.

    - A: The prior does influence the search; it favours \(+1\), which is why that action gets the
      most visits when values give no guidance.
    - C: All three actions are visited, so exploration is not the limitation.
    - D: The leaf value does not affect the dynamics; next states still differ for each action.

**Q7.** After each search, the policy prior is trained towards the root visit distribution. Why does this improve the agent?

- A. Search improves on the prior, so the prior moves towards it
- B. Matching the visits makes the prior uniform, which maximises exploration
- C. The visits record the actual rewards, so the prior learns the reward function
- D. Training on visits removes the need to run search when the agent acts

??? success "Answer"
    **A.** Search looks ahead with the model and corrects the prior, so the visit distribution is an
    improved policy. Distilling it makes the next search start from better guesses.

    - B: Visit distributions concentrate on good actions; they are far from uniform.
    - C: Visits record search preferences, not rewards; rewards are learned by the reward head.
    - D: The agent still searches when acting; the improved prior makes the search more efficient.

**Q8.** A seven-joint robot arm takes continuous torque commands. Why is tree search with pUCT not used directly on its actions?

- A. A tree search needs a model that reconstructs camera images
- B. Torques have no reward signal, so values cannot be backed up
- C. The tree needs a short list of actions to branch over
- D. Continuous actions make the latent dynamics non-differentiable

??? success "Answer"
    **C.** pUCT chooses among a small set of discrete edges at each node. A continuous action space
    cannot be enumerated, so sampling-based MPC is used instead.

    - A: Tree search over a learned model needs no reconstruction at all.
    - B: Reward depends on the arm's state, not on whether actions are discrete; values can be
      backed up for any action type.
    - D: Continuous actions are, if anything, easier to differentiate through; differentiability is
      not the obstacle.

**Q9.** A latent MPC planner with horizon \(H = 5\) cannot solve a task whose reward arrives only about 60 steps after the start. Which change addresses this most directly?

- A. Raise the horizon to 60, so the planner sees the reward directly
- B. Sample many more candidate sequences in each planner iteration
- C. Add a learned terminal value at the end of the 5-step horizon
- D. Add a decoder, so the planner can compare predicted images

??? success "Answer"
    **C.** A terminal value trained by TD learning ranks the end states of short plans by their
    long-term prospects, which is what the planner is missing.

    - A: A 60-step horizon multiplies planning cost and compounds model error over 60 steps.
    - B: More samples cannot help when every candidate has the same predicted return of zero.
    - D: Predicted images do not tell the planner which state is closer to the distant reward.

**Q10.** A consistency loss makes predicted latents match encodings of real future observations produced by a slowly updated target encoder that receives no gradient. What does the slow, gradient-free target prevent?

- A. It prevents the dynamics from overfitting to the observed rewards
- B. It prevents the consistency loss from needing any future observations
- C. It prevents the encoder from ever changing during training
- D. It prevents chasing a moving target and a trivial constant latent

??? success "Answer"
    **D.** If the target were optimised by the same loss, mapping every observation to one constant
    latent would satisfy it perfectly. A slow, gradient-free target keeps the target stable and
    removes that shortcut.

    - A: Reward overfitting is unrelated; the target encoder concerns the latent consistency loss.
    - B: The loss still needs the real future observations; they are what the target encoder encodes.
    - C: The online encoder still learns, and the target follows it slowly.

## Open source tools

- [mctx](https://github.com/google-deepmind/mctx): a JAX library for tree search with learned
  models.
- [LightZero](https://github.com/opendilab/LightZero): implementations of tree search over learned
  models, including the consistency-loss variant.
- [TD-MPC2](https://github.com/nicklashansen/tdmpc2): official code and checkpoints for latent MPC
  with a terminal value.

## Further reading

- [Schrittwieser et al. (2020), *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*](https://arxiv.org/abs/1911.08265)
- [Grimm et al. (2020), *The Value Equivalence Principle for Model-Based Reinforcement Learning*](https://arxiv.org/abs/2011.03506)
- [Ye et al. (2021), *Mastering Atari Games with Limited Data*](https://arxiv.org/abs/2111.00210)
- [Hansen, Su and Wang (2024), *TD-MPC2: Scalable, Robust World Models for Continuous Control*](https://arxiv.org/abs/2310.16828)
