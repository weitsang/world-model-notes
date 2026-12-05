# Week 3: Learning Dynamics Models for Control

## Learning objectives

By the end of this week, you should be able to:

- Compute a temporal-difference error and explain how an actor and a critic use it.
  *(apply)*
- Distinguish aleatoric from epistemic uncertainty in a learned dynamics model and explain how an
  ensemble exposes the second. *(analyse)*
- Implement model-predictive control with the cross-entropy method on a learned model, and
  justify executing only the first planned action. *(apply, evaluate)*
- Predict how model error grows with rollout length and choose a rollout length for generating
  synthetic data. *(analyse, evaluate)*

## Scope and prerequisites

Week 1 (Markov decision processes, model-free and model-based learning, model exploitation) and
Week 2 (Gaussian likelihoods). No previous reinforcement learning course is assumed: the first
section gives the reinforcement learning that later weeks use. This week assumes that the agent
observes a low-dimensional state (joint angles, velocities), so that dynamics and control can be
studied without images; Week 4 returns to images.

## Before this week

??? question "In the cart example of Week 2, what happened to the position uncertainty when the filter ran its predict step for 20 steps without observations?"
    It grew at every step, from about 0.10 m after one step to about 0.33 m after 20, because each
    step adds process noise and spreads velocity uncertainty into position. Predicting without
    correcting accumulates uncertainty.

??? question "Why does a policy optimised inside a learned model tend to find the model's errors?"
    The optimiser searches for actions with high predicted return. Where the model is wrong in the
    policy's favour, the predicted return is high, so the optimiser is drawn to exactly those
    places (Week 1).

## A reinforcement learning primer

This section gives the minimum reinforcement learning that Weeks 3 to 5 build on.

### Returns and value functions

The **return** from time \(t\) is \(G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}\), and the agent seeks a
policy that maximises \(J(\pi) = \mathbb{E}_\pi[G_0]\). **Value functions** predict the return:

\[
    V^\pi(s) = \mathbb{E}_\pi\!\left[G_t \mid s_t = s\right], \qquad
    Q^\pi(s, a) = \mathbb{E}_\pi\!\left[G_t \mid s_t = s, a_t = a\right].
\]

\(V^\pi(s)\) answers "how good is it to be in \(s\) and then follow \(\pi\)?", and \(Q^\pi(s, a)\)
answers "how good is it to take \(a\) in \(s\) and then follow \(\pi\)?". They are related by
\(V^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}[Q^\pi(s, a)]\).

### Bellman equations and temporal-difference learning

Splitting the return into the first reward and the discounted remainder, \(G_t = r_t + \gamma G_{t+1}\),
gives the **Bellman equation**

\[
    V^\pi(s) = \mathbb{E}_{a \sim \pi,\, s' \sim P}\!\left[R(s, a) + \gamma V^\pi(s')\right].
\]

The transition \(P\) appears inside the expectation. A model-free method estimates the expectation
from sampled real transitions; a model-based method can sample it from a learned \(\hat P\).

**Temporal-difference (TD) learning** turns the Bellman equation into an update rule. Given one
transition \((s, a, r, s')\), the **TD error** is

\[
    \delta = r + \gamma V(s') - V(s),
\]

and the estimate \(V(s)\) is moved a small step towards the **bootstrapped target**
\(r + \gamma V(s')\), which uses the current estimate of the next state's value in place of the
unknown remainder of the return. Q-learning applies the same idea to \(Q\), with
\(\max_{a'} Q(s', a')\) in the target.

!!! example "Worked example: one TD update"
    Let \(V(s) = 2.0\), \(V(s') = 3.0\), \(\gamma = 0.9\), and suppose the transition gives \(r = 1\).
    The target is \(1 + 0.9 \times 3.0 = 3.7\) and \(\delta = 3.7 - 2.0 = 1.7\). The outcome was better
    than \(V(s)\) predicted, so with a step size of 0.1 the estimate becomes
    \(2.0 + 0.1 \times 1.7 = 2.17\).

### Policy gradients and actor-critic methods

Instead of deriving a policy from values, a policy \(\pi_\psi(a \mid s)\) can be parameterised
directly and improved by gradient ascent on \(J\). The **policy gradient theorem** gives

\[
    \nabla_\psi J(\psi) = \mathbb{E}_{\pi_\psi}\!\left[\sum_t \nabla_\psi \log \pi_\psi(a_t \mid s_t)\, \big(G_t - b(s_t)\big)\right],
\]

where \(b(s_t)\) is any **baseline** that does not depend on \(a_t\). The update makes actions that
led to a better-than-baseline return more likely. Subtracting a baseline leaves the expected
gradient unchanged (its contribution averages to zero over actions) but reduces its variance; the
usual choice is \(b(s_t) = V(s_t)\), and \(G_t - V(s_t)\) is then called the **advantage**.

An **actor-critic** agent combines the two ideas.

![The actor chooses actions; the critic computes the TD error, which updates the critic and scales the actor's update.](assets/figures/w3-actor-critic.svg)

- The **actor** \(\pi_\psi\) learns what to do.
- The **critic** \(v_\xi\) learns how good states are, by TD learning.
- The critic's TD error serves as an estimate of the advantage, and it scales the actor's policy
  gradient step.

??? note "Source: reinforcement learning background"
    R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd edition, MIT
    Press, 2018, Chapters 3, 6 and 13 ([free online](http://incompleteideas.net/book/the-book-2nd.html)).
    The off-policy actor-critic used later this week is Soft Actor-Critic: T. Haarnoja, A. Zhou,
    P. Abbeel and S. Levine, ICML 2018, [arXiv:1801.01290](https://arxiv.org/abs/1801.01290).

## Learning a dynamics model and its uncertainty

### A one-step model by supervised learning

The simplest world model for a low-dimensional state is a network trained by supervised learning
on a replay buffer \(\mathcal{D} = \{(s_t, a_t, r_t, s_{t+1})\}\) of real transitions. Two practical
choices matter.

1. **Predict the change of state.** Over one short time step most of the state is unchanged. A
   network that predicts \(s_{t+1}\) directly must reproduce \(s_t\) almost exactly before it can
   represent the small change; a network that predicts \(\Delta_t = s_{t+1} - s_t\) only has to
   represent the change, and the prediction is \(\hat s_{t+1} = s_t + f_\theta(s_t, a_t)\).
2. **Normalise inputs and outputs** with the mean and standard deviation of the data, since joint
   angles, velocities and rewards differ in scale by orders of magnitude.

A deterministic model minimises squared error. A **probabilistic** model outputs a Gaussian with
mean \(\mu_\theta(s, a)\) and diagonal covariance \(\Sigma_\theta(s, a)\), and minimises the negative
log-likelihood of the observed changes:

\[
    \mathcal{L}(\theta) = \sum_{(s, a, s') \in \mathcal{D}}
    \left[\mu_\theta - \Delta\right]^\top \Sigma_\theta^{-1} \left[\mu_\theta - \Delta\right] + \log\det \Sigma_\theta .
\]

The first term penalises errors less where the model predicts a large variance; the second term
penalises large variances. The model therefore learns a large variance where the data is noisy
and a small variance where it is predictable.

### Two kinds of uncertainty

A prediction can be uncertain for two different reasons.

| | Aleatoric uncertainty | Epistemic uncertainty |
| --- | --- | --- |
| Source | randomness of the system itself (noise, unmodelled effects) | lack of data: the model has not seen this region |
| Reduced by more data? | no | yes |
| How to represent it | predict a distribution, such as a Gaussian with learned variance | represent uncertainty about the model itself, for example with an ensemble |

A single probabilistic network represents aleatoric uncertainty through \(\Sigma_\theta\). Its
variance estimate, however, is itself trustworthy only where there is data: far from the data, a
network can predict a confident small variance just as easily as a large one. Epistemic
uncertainty needs a different mechanism.

An **ensemble** trains \(E\) probabilistic networks (typically \(E = 5\)), each from a different
random initialisation and on its own bootstrap resample of the data (sampled with replacement).
Where data is plentiful the members agree, because all of them are fitted to it. Where data is
absent, nothing constrains them, and their predictions diverge. **Disagreement between members**
is therefore a signal of epistemic uncertainty.

!!! example "Worked example: agreement and disagreement"
    In the runnable example below, five members are fitted to transitions with angles between
    \(-1\) and \(1\) radian. At angle 0.5 the standard deviation of their predicted next velocity is
    0.002; at angle 1.5 it is 0.006; at angle 3.0 it is 0.065, about 34 times larger. Each member
    alone gives no warning at angle 3.0; the spread across members does.

### Using an ensemble against exploitation

To predict the outcome of an action sequence, a set of **particles** is propagated through the
ensemble: each particle is assigned to a member and samples its next state from that member's
Gaussian. The planner scores an action sequence by the **average** predicted return over
particles. A sequence that looks excellent only because one member is wrong in its favour scores
poorly on average, because the other members do not share that error. Averaging over an ensemble
is the first of the remedies for model exploitation promised in Week 1.

??? note "Source: probabilistic ensembles with trajectory sampling"
    K. Chua, R. Calandra, R. McAllister and S. Levine, "Deep Reinforcement Learning in a Handful
    of Trials using Probabilistic Dynamics Models", NeurIPS 2018,
    [arXiv:1805.12114](https://arxiv.org/abs/1805.12114). The method (PETS) combines a probabilistic
    ensemble with CEM planning. The authors report that it matches the asymptotic performance of
    model-free algorithms on several continuous-control benchmarks, using 8 and 125 times fewer
    samples than SAC and PPO on the half-cheetah task.

## Planning with a learned model: MPC and the cross-entropy method

### Model-predictive control

With a model, an agent can choose actions without any policy network, by planning at every step.
**Model-predictive control** (MPC), also called receding-horizon control, repeats three steps:

1. At the current state \(s_t\), search for the action sequence \(a_{t:t+H-1}\) that maximises the
   predicted return over a short horizon \(H\) under the model.
2. Execute only the **first** action \(a_t\).
3. Observe the real next state \(s_{t+1}\) and search again from there.

Executing one action and then replanning means that the plan never runs open-loop for long: each
real observation replaces the model's prediction of the current state, so model errors in the
later part of a plan are corrected before they are acted on.

### The cross-entropy method

The search over action sequences can be done by the **cross-entropy method** (CEM), a simple
gradient-free optimiser:

1. Keep a Gaussian over action sequences, with a mean and a standard deviation for every step and
   action dimension.
2. Sample \(N\) candidate sequences and evaluate each with the model (averaging over particles).
3. Keep the best \(N_e\) sequences, the **elites**.
4. Refit the mean and standard deviation to the elites, and repeat for a few iterations.
5. Return the first action of the final mean.

CEM needs no gradients of the model, and the \(N\) candidates can be evaluated in parallel. Its
cost is computation at decision time: \(N \times H \times (\text{iterations}) \times (\text{particles})\)
model evaluations for every real action. Week 5 shows how a learned value function at the end of
the horizon allows a much shorter \(H\).

!!! example "Worked example: one CEM iteration in one dimension"
    A plan of one step chooses a torque \(u\), with reward \(-(u - 0.7)^2\) under the model. Start
    from mean 0 and standard deviation 1, and sample five candidates: \(-1.2, -0.4, 0.3, 0.9, 1.6\).
    Their rewards are \(-3.61, -1.21, -0.16, -0.04, -0.81\). The two elites are 0.9 and 0.3, so the
    new mean is 0.6 and the new standard deviation is 0.3. One iteration has moved the search close
    to the best torque and narrowed it.

## Compounding error and short rollouts

Planning at every step is expensive. The alternative from Week 1 (Dyna) is to use the model to
**generate synthetic transitions** on which a model-free learner is trained, so that acting needs
only one pass of a policy network. The question is how long each model rollout should be.

**Compounding error.** In a multi-step rollout, the model's prediction at one step becomes its
input at the next. A small one-step error moves the input slightly away from the real state, the
next prediction starts from that wrong input, and its own error is added. Errors therefore grow
with the rollout length, and the imagined states also drift towards regions with little training
data, where the model's errors are larger still.

![A single long model rollout drifts away from the real trajectory as errors accumulate.](assets/figures/w3-branches.svg)

There is a trade-off.

- **Long rollouts** from the start of an episode show the policy long-term consequences, but the
  later states are increasingly fictional.
- **Very short rollouts** stay accurate but add little information beyond the real data.

The resolution is to **branch short rollouts from real states**. Sample many states from the replay
buffer, which together cover the states the policy has visited, and roll the current policy
forward in the model for only \(k\) steps (often 1 to 5) from each.

![Short model rollouts branched from many real states stay close to real data.](assets/figures/w3-branches2.svg)

Every imagined state is then at most \(k\) model steps from a real one, so the error stays bounded,
while the many starting points give coverage of the whole state distribution. The resulting
algorithm is:

1. Train an ensemble of probabilistic models on the real data.
2. From many real states, roll out the current policy in the model for \(k\) steps, choosing a
   random ensemble member at each step, and add the generated transitions to a model buffer.
3. Train an off-policy actor-critic (such as Soft Actor-Critic) mostly on the model buffer, with
   many gradient steps per real step.
4. Collect more real data with the improved policy, and repeat.

??? note "Source: branched model rollouts"
    M. Janner, J. Fu, M. Zhang and S. Levine, "When to Trust Your Model: Model-Based Policy
    Optimization", NeurIPS 2019, [arXiv:1906.08253](https://arxiv.org/abs/1906.08253). The method
    (MBPO) derives a bound on the gap between the return under the model and the true return that
    grows with both the model error and the rollout length, and reports that short branched
    rollouts match the asymptotic performance of the best model-free methods with much better
    sample efficiency.

| | Planning at every step | Training a policy on short rollouts |
| --- | --- | --- |
| Uses the model to | search for actions online (MPC with CEM) | generate training data (Dyna-style) |
| Policy network | none | an actor and a critic |
| Computation at decision time | high: a search for every action | low: one network evaluation |
| Protection against model error | ensemble averaging and replanning | ensemble and short branched rollouts |

## Runnable example: ensemble, compounding error and MPC

The program below is runnable with NumPy alone:
[week3_ensemble_mpc.py](examples/week3_ensemble_mpc.py). It fits five least-squares models with
cubic features to bootstrap resamples of 300 noisy transitions of a damped pendulum, then measures
ensemble disagreement, open-loop error growth, and MPC with CEM on the learned ensemble.

```python
--8<-- "week3_ensemble_mpc.py"
```

Output:

```text
1. Disagreement between ensemble members (std of predicted next velocity)
   angle 0.5 (inside the data): 0.00192
   angle 1.5 (outside the data): 0.00581
   angle 3.0 (outside the data): 0.06521

2. Open-loop error of one member: mean |angle error| over 100 starts inside the data
    1 steps: 0.0018 rad
    5 steps: 0.0081 rad
   20 steps: 0.0192 rad
   60 steps: 0.0604 rad

3. MPC with CEM on the learned ensemble: hold the angle at 0.4 rad
   step 10: angle = 0.330, velocity = 0.346
   step 20: angle = 0.423, velocity = -0.032
   step 50: angle = 0.403, velocity = -0.005
```

The three parts illustrate the three ideas. Disagreement grows by a factor of about 34 between an
angle inside the data and an angle far outside it. The open-loop error of a single member grows
about 33-fold from 1 to 60 steps, although each one-step prediction is accurate. MPC holds the
pendulum at the target angle with the same imperfect model, because each real observation corrects
the state from which the next plan starts.

## Practice problems

??? question "Problem 1: when does replanning stop helping?"
    In `week3_ensemble_mpc.py`, change the target angle from 0.4 to 1.4 rad, which requires states
    outside the training data, and run MPC again.

    1. Before running it, predict whether MPC will still reach the target and explain the
       prediction using the ensemble's disagreement.
    2. Run it and report the result.
    3. Propose a way to use the ensemble's disagreement inside the CEM cost to make the agent
       either collect data near the new target or avoid it, and state which you would choose for a
       physical robot.

??? question "Problem 2: choosing a rollout length"
    A model's average one-step error is small, but the example shows open-loop error growing about
    33-fold over 60 steps. A colleague proposes to train a policy on 60-step model rollouts from the
    initial state "to see long-term consequences".

    Explain what the policy will learn from the later parts of these rollouts. Propose an
    alternative that still lets the policy account for consequences beyond five steps, and name the
    component that carries that long-term information.

## Summary

- Value functions predict return and satisfy Bellman equations. TD learning moves an estimate
  towards a bootstrapped target \(r + \gamma V(s')\). Policy gradients make actions with a positive
  advantage more likely; a baseline reduces variance without bias. An actor-critic pairs a policy
  with a learned value function.
- A one-step dynamics model is learned by supervised learning, preferably predicting the change of
  state with a probabilistic output.
- Aleatoric uncertainty is randomness in the system; epistemic uncertainty is lack of data. An
  ensemble exposes epistemic uncertainty through disagreement, and averaging predicted returns over
  members penalises plans that exploit one member's error.
- MPC with CEM searches for an action sequence in the model, executes only the first action, and
  replans after each real observation, which corrects model errors.
- Model error compounds with rollout length. Short rollouts branched from many real states keep
  generated data accurate while covering the visited states.

## Check your understanding

??? question "Why does MPC execute only the first planned action?"
    After each real step, the observed state replaces the model's prediction. Replanning from it
    corrects errors that the model made in its prediction of that state, before they affect the
    next action.

??? question "Would collecting much more data in the same region reduce aleatoric uncertainty?"
    No. Aleatoric uncertainty is randomness of the system itself. More data reduces epistemic
    uncertainty, the model's ignorance, but not the system's noise.

??? question "Why are synthetic rollouts branched from real states rather than started from the initial state?"
    Errors compound with each model step. Starting from real states keeps every imagined state
    within a few model steps of real data, while the many starting states still cover the states
    the policy visits.

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** A critic estimates \(V(s) = 2.0\) and \(V(s') = 3.0\). A transition from \(s\) to \(s'\) gives reward \(r = 1\), and \(\gamma = 0.9\). What does a TD update do?

- A. It computes \(\delta = -1.7\) and lowers \(V(s)\)
- B. It computes \(\delta = 2.0\) and raises \(V(s)\)
- C. It computes \(\delta = 1.7\) and raises \(V(s)\)
- D. It computes \(\delta = 1.0\) and raises \(V(s)\)

??? success "Answer"
    **C.** \(\delta = r + \gamma V(s') - V(s) = 1 + 2.7 - 2.0 = 1.7\). A positive error means the
    outcome was better than predicted, so \(V(s)\) moves up.

    - A: The sign is reversed: this computes \(V(s) - (r + \gamma V(s'))\) instead of the target
      minus the estimate.
    - B: This uses \(r + V(s') - V(s)\), leaving out the discount factor.
    - D: This uses only the reward and ignores the bootstrapped value of the next state.

**Q2.** A policy-gradient learner subtracts the baseline \(V(s_t)\) from the return in its update. What does the baseline change?

- A. It removes a bias that the plain return estimate would otherwise contain
- B. It lowers the variance of the gradient estimate but not its mean
- C. It makes every advantage positive, so that actions are only reinforced
- D. It lets the policy ignore states whose value is below the average

??? success "Answer"
    **B.** A baseline that does not depend on the action contributes zero to the expected gradient,
    so the mean is unchanged, but it centres the returns and reduces the spread of the estimate.

    - A: The plain return estimate is already unbiased. The baseline helps with variance, not bias.
    - C: Subtracting \(V(s_t)\) makes about half of the advantages negative, which is what lets the
      update discourage worse-than-expected actions.
    - D: The baseline changes how actions within a state are compared; it does not remove states
      from learning.

**Q3.** For two state-action pairs an ensemble of five probabilistic models gives these predictions. Pair 1: all members predict nearly the same mean, each with a large variance. Pair 2: the members' means differ widely, each with a small variance. What do these patterns indicate?

- A. Pair 1 shows noise in the system; pair 2 shows a lack of data
- B. Pair 1 shows a lack of data; pair 2 shows noise in the system
- C. Both pairs show noise in the system, of different sizes
- D. Both pairs show a lack of data, in different regions

??? success "Answer"
    **A.** Agreement on a wide distribution means the data consistently shows randomness
    (aleatoric). Disagreement between confident members means the data does not pin the model down
    (epistemic).

    - B: This reverses the two. Disagreement between members, not the size of each member's
      variance, is the sign of missing data.
    - C: Pair 2's members are each confident; their spread comes from fitting different functions,
      not from noise in the observations.
    - D: Pair 1's members agree, which they would not do in a region without data.

**Q4.** A model of a robot arm sampled every 10 ms is trained to predict \(s_{t+1}\) directly and performs poorly. Predicting \(s_{t+1} - s_t\) instead works well. Which explanation is best?

- A. The change of state always follows a Gaussian, unlike the state
- B. Predicting the change removes the need to normalise the inputs
- C. Predicting the change makes the system satisfy the Markov property
- D. Over 10 ms the change is small, so the state need not be copied

??? success "Answer"
    **D.** In a short step most of \(s_{t+1}\) equals \(s_t\). A direct model must reproduce
    \(s_t\) precisely before it can represent the small change; a model of the change starts from
    zero and learns only what moves.

    - A: Neither the state nor its change is guaranteed to be Gaussian; this is not the reason.
    - B: Inputs and outputs still need normalising, because their scales still differ.
    - C: Whether the system is Markov depends on what the state contains, not on what the model
      predicts.

**Q5.** An MPC controller plans 15 actions ahead with CEM but executes only the first before planning again. What is the main reason?

- A. The remaining 14 planned actions are random samples rather than optimised ones
- B. CEM optimises only the first action, so the rest of the plan has no meaning
- C. Executing all 15 actions would take more time than the control loop allows
- D. The next real observation corrects the model's error before the next action

??? success "Answer"
    **D.** Replanning from each real state means the model's predictions are never trusted for long.
    Errors in the predicted state after one step are replaced by the real state before they can
    affect later actions.

    - A: All 15 actions are optimised together; the later ones are just less reliable because they
      depend on longer model predictions.
    - B: CEM optimises the whole sequence; the first action is chosen in light of the rest.
    - C: Executing a stored plan is cheap. The cost of MPC is the planning, not the execution.

**Q6.** A planner scores two action sequences with a five-member ensemble. Sequence X has predicted returns 100, 0, 0, 0, 0; sequence Y has 40, 40, 40, 40, 40. The planner averages over members. Which sequence is chosen, and why is that useful?

- A. X, because the highest possible outcome matters most when exploring
- B. Y, because a return predicted by only one member is likely a model error
- C. X, because one member might be correct and the planner should not miss it
- D. Neither, because the planner treats the two sequences as tied

??? success "Answer"
    **B.** Y averages 40 and X averages 20. X's high score depends on one member, which is the
    pattern produced when an action sequence exploits one model's error.

    - A: Choosing by the maximum over members would invite exactly the exploitation that averaging
      is meant to prevent.
    - C: It is possible, but the planner cannot tell, and acting on one member's optimism is how
      exploitation happens.
    - D: The averages are 20 and 40, so they are not tied.

**Q7.** A one-step model has an average error of 0.0018 rad. A student concludes: "the model is almost exact, so a 60-step open-loop rollout will be just as accurate." What is the main flaw?

- A. The one-step error was measured on the training data, not on test data
- B. Sixty steps is longer than the discount factor allows the agent to value
- C. Each prediction becomes the next input, so the errors build on each other
- D. The ensemble members disagree, so a single member cannot be used for rollouts

??? success "Answer"
    **C.** In a rollout the model's slightly wrong output is its next input, so errors accumulate
    and the state drifts towards regions where the model is worse. The runnable example shows the
    error growing about 33-fold over 60 steps.

    - A: The example measures error on fresh starting states; even a perfectly measured one-step
      error does not stay the same over many steps.
    - B: The discount factor weights rewards; it does not limit how accurate a prediction can be.
    - D: A single member can be rolled out; the issue arises for each member separately.

**Q8.** A policy is trained on synthetic transitions from model rollouts of \(k\) steps branched from states in the replay buffer. Why is \(k\) usually between 1 and 5?

- A. Each imagined state stays within a few model steps of real data
- B. Short rollouts are cheaper, so many more of them can be generated
- C. Short rollouts let the policy be trained without any real data
- D. Rollouts longer than five steps cannot be stored in a replay buffer

??? success "Answer"
    **A.** Error compounds with each model step, so short branches keep the synthetic states close
    to the real states they start from, while many starting states provide coverage.

    - B: Short rollouts are cheaper, but the same total number of model steps could be spent on
      fewer long rollouts; the reason for keeping them short is accuracy.
    - C: The branches start from real states and the model is trained on real data, so real data
      remains essential.
    - D: Replay buffers store individual transitions; rollout length is not limited by storage.

**Q9.** A small legged robot must choose an action every 10 ms with a weak on-board processor; a powerful computer is available off-line between runs. Which use of a learned model fits best?

- A. Plan online with CEM at every step, since this needs no policy network
- B. Train a policy off-line on model rollouts; acting is one network pass
- C. Plan online with very long horizons, since the robot must avoid falls
- D. Train no model, since a model cannot be evaluated quickly enough on board

??? success "Answer"
    **B.** The constraint is computation at decision time. Training a policy off-line on model data
    moves the expensive work off the robot; acting is then a single forward pass.

    - A: Online CEM evaluates thousands of model rollouts per action, which a weak processor cannot
      do every 10 ms.
    - C: Longer horizons make online planning even more expensive and its predictions less accurate.
    - D: The model never has to run on board if it is used off-line to train the policy.

**Q10.** CEM planning with a single deterministic model finds plans that the model rates highly but that fail on the real system, in states far from the training data. Which change most directly addresses this?

- A. Use an ensemble and average the predicted return over its members
- B. Extend the planning horizon so the planner sees more consequences
- C. Evaluate more candidate sequences in each CEM iteration
- D. Train the single model for more epochs on the same data set

??? success "Answer"
    **A.** The failure is exploitation of model error where data is missing. Averaging over
    members that disagree in those regions lowers the score of plans that rely on one model's
    error.

    - B: A longer horizon adds more steps of compounding error and gives the planner more room to
      exploit.
    - C: More candidates make the search better at finding whatever the model rates highly,
      including its errors.
    - D: More training on the same data does not tell the model anything about regions without data.

## Open source tools

- [MBRL-Lib](https://github.com/facebookresearch/mbrl-lib): implementations of probabilistic
  ensembles, MPC with CEM, and branched-rollout policy optimisation.
- [Gymnasium MuJoCo tasks](https://gymnasium.farama.org/environments/mujoco/): `HalfCheetah-v5`,
  and the classic-control `Pendulum-v1` for experiments on a laptop.

## Further reading

- [Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, Chapters 3, 6 and 13](http://incompleteideas.net/book/the-book-2nd.html)
- [Chua et al. (2018), *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models*](https://arxiv.org/abs/1805.12114)
- [Janner et al. (2019), *When to Trust Your Model: Model-Based Policy Optimization*](https://arxiv.org/abs/1906.08253)
- [Haarnoja et al. (2018), *Soft Actor-Critic*](https://arxiv.org/abs/1801.01290)
