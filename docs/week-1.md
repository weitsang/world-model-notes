# Week 1: What Is a World Model?

## Learning objectives

By the end of this week, you should be able to:

- Formulate a control task as a Markov decision process and identify the transition, reward and
  observation that a world model must predict. *(apply)*
- Compare model-free and model-based learning in terms of real experience, computation and the
  errors each can make, and choose one for a stated constraint. *(analyse, evaluate)*
- Explain why an agent that separates representation, prediction and decision can learn most of
  its parameters without reward. *(understand)*
- Diagnose model exploitation in a policy trained inside a learned model and propose a remedy.
  *(analyse)*

## Scope and prerequisites

This week assumes conditional probability and expectation, and the idea of a neural network
trained by gradient descent. No reinforcement learning background is assumed: the vocabulary of
agents, states, actions and rewards is introduced here, and Week 3 adds value functions. The
symbols used throughout the course are listed on the [notation page](notation.md).

## Before this week

??? question "A die is rolled twice. Given that the first roll is 6, what is the probability that the sum is at least 10? How does the condition change the answer compared with not knowing the first roll?"
    Given a first roll of 6, the sum is at least 10 when the second roll is 4, 5 or 6, so the
    probability is \(3/6 = 1/2\). Without the condition, 6 of the 36 equally likely pairs have a sum
    of at least 10, so the probability is \(1/6\). Conditioning on known information changes a
    prediction; a world model is a conditional distribution of this kind.

??? question "A network is trained to predict tomorrow's temperature from today's. Why might its error on a day with an unusually extreme temperature be larger than its average test error?"
    The network is fitted to the training distribution. An extreme day lies in a region with few
    or no training examples, so nothing constrains the prediction there. The same issue appears
    when a learned model is asked about situations that its training data did not cover.

## Predicting the consequences of actions

Before crossing a busy road, a person does not step out to see what happens. They imagine the
cars moving, estimate whether they can reach the other side in time, and only then act. The
decision uses an internal model of how the world responds to actions.

A **world model** is a learned version of that idea: a model, fitted to data, that predicts how an
environment changes in response to an agent's actions. The course uses the following working
definition.

!!! note "Working definition"
    A world model is a learned approximation \(p_\theta(s_{t+1} \mid s_t, a_t)\) of an
    environment's transition dynamics. It is often paired with a **reward model**
    \(\hat r_\theta(s_t, a_t)\) and, when the agent receives raw observations such as images
    instead of the true state, with an **observation model** that relates observations \(o_t\) to a
    compact internal state.

![The agent can either act in the environment or query a learned world model with a candidate action.](assets/figures/w1-loop.svg)

Three uses of such a model recur all semester.

1. **Planning.** The agent asks "what happens if I take action \(a\)?" for several candidate
   actions and compares the predicted outcomes before acting.
2. **Learning from imagined experience.** Real interaction is often slow, expensive or dangerous
   (a physical robot, a car on a road). If the model generates plausible experience, a policy can
   be trained mostly on that experience and needs fewer real trials.
3. **Reuse.** The dynamics of a world do not depend on the goal. A model that has learned how a
   robot arm moves can be reused when the reward changes from "stack the blocks" to "sort the
   blocks", whereas a policy trained for stacking cannot.

??? note "Source: the idea of an internal model"
    The proposal that minds carry a "small-scale model" of external reality, used to try out
    alternatives before acting, is from K. Craik, *The Nature of Explanation* (Cambridge University
    Press, 1943).

### States, actions and the Markov decision process

To make the definition precise, the course uses the standard language of sequential decisions.
An **agent** interacts with an **environment** in discrete time steps \(t = 0, 1, 2, \dots\). At
each step the agent is in state \(s_t\), chooses an action \(a_t\), receives a scalar reward
\(r_t\), and the environment moves to a new state \(s_{t+1}\). This loop is a **Markov decision
process** (MDP), a tuple \((\mathcal{S}, \mathcal{A}, P, R, \gamma)\):

| Symbol | Meaning |
| --- | --- |
| \(\mathcal{S}\), \(\mathcal{A}\) | the set of states and the set of actions |
| \(P(s' \mid s, a)\) | transition distribution: the true dynamics of the environment |
| \(R(s, a)\) | expected immediate reward for taking action \(a\) in state \(s\) |
| \(\gamma \in [0, 1)\) | discount factor that weights later rewards less than earlier ones |

The **Markov property** states that the next state depends only on the current state and action:

\[
    P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0) = P(s_{t+1} \mid s_t, a_t).
\]

The property allows the transition to be random; it only says that older history adds no further
information once \(s_t\) is known. Whether a description of the world is Markov depends on what
the state contains. The position of a thrown ball alone is not Markov, because two balls at the
same position can be moving in different directions; position together with velocity is.

The agent's behaviour is a **policy** \(\pi(a \mid s)\). Its goal is to maximise the expected
**discounted return**

\[
    J(\pi) = \mathbb{E}_{\pi, P}\!\left[\sum_{t=0}^{\infty} \gamma^t r_t\right].
\]

The discount \(\gamma\) keeps the infinite sum finite when rewards are bounded, and it sets how far
ahead the agent effectively looks: a reward \(k\) steps away is multiplied by \(\gamma^k\). In this
language, a world model is a learned estimate \(\hat P\) of \(P\), often with a learned reward
\(\hat r_\theta\). The true \(P\) is unknown to the agent, which can only sample from it by acting.

!!! example "Worked example: what the model must predict in CarRacing"
    In Gymnasium's `CarRacing-v3` task the agent sees a \(96 \times 96\) colour image of a car on a
    randomly generated track, seen from above. The action is a vector of three numbers (steering,
    gas, brake). The reward is \(-0.1\) per frame plus \(1000/N\) for each of the \(N\) track tiles
    visited, so a car that covers the whole track in 1000 frames earns
    \(1000 - 0.1 \times 1000 = 900\).

    - **Transition.** The model must predict the next image (or a compact summary of it) from the
      current one and the action.
    - **Reward.** The reward depends on which tiles are newly visited, which the model can infer
      from the predicted images.
    - **What one image does not contain.** A single frame shows where the car is but not how fast
      it is moving. Two frames taken \(\Delta t\) apart show a displacement, from which a speed
      can be estimated.

### Observations are not states

The last point of the worked example is general. In CarRacing the agent does not receive the
car's position, velocity or the track geometry as numbers; it receives pixels, and one frame does
not determine the velocity. Such a task is a **partially observable** MDP (POMDP): the agent
receives an observation \(o_t\) generated from the hidden state and must infer what it needs from
the history of observations.

This is why most world models in the course have two parts:

- an **encoder** that maps observations, or a short history of them, to a learned **latent state**
  \(z_t\); and
- a **dynamics model** that predicts how the latent state changes under actions.

The latent state is not the true state \(s_t\). It is whatever internal summary lets the model
predict well. Week 2 shows how to learn it.

## Model-free and model-based learning

There are two broad ways to obtain a good policy.

**Model-free** methods learn a policy or a value function directly from real experience and never
represent \(P\). Q-learning, policy gradient methods and their deep-learning versions are
model-free. They make no assumptions about the dynamics, but they usually need a very large number
of real interactions.

**Model-based** methods first learn \(\hat P\) (and \(\hat r_\theta\)) from experience, then use
the model either to **plan**, by searching over actions inside the model, or to **generate
synthetic experience** on which a policy is trained.

| | Model-free | Model-based |
| --- | --- | --- |
| What is learned | a policy and/or a value function | a dynamics and reward model, plus a policy, value function or planner |
| Real experience needed | a large amount | usually much less |
| Computation per real step | low | higher: model training, planning or imagined rollouts |
| Characteristic error | slow, high-variance learning | **model bias**: the policy is optimised for the model, not for the world |
| When the reward changes | relearn from scratch | the dynamics model can be reused |

The choice is a trade between two resources. When real experience is cheap and computation is
limited (a fast simulator), model-free learning is often simpler. When real experience is
expensive and computation is available (a physical robot), a model is worth its cost.

### Learning, planning and acting in one loop

The simplest complete model-based agent interleaves three processes at every real step:

1. **Act** in the environment and observe a transition \((s, a, r, s')\).
2. **Learn** from it twice: update the value estimates as a model-free agent would (the *direct*
   update), and store or fit the transition in the model.
3. **Plan**: draw \(k\) state-action pairs seen before, ask the model what happens, and apply the
   same value update to these simulated transitions.

This loop is called **Dyna**; with Q-learning as the value update it is **Dyna-Q**. Planning costs
only computation, so with \(k\) planning updates per real step, each real transition is used many
times. The [runnable example](#runnable-example-dyna-q-on-a-maze) below measures the effect.

??? note "Source: Dyna"
    R. S. Sutton, "Dyna, an integrated architecture for learning, planning, and reacting", *ACM
    SIGART Bulletin* 2(4), 1991, [doi:10.1145/122344.122377](https://doi.org/10.1145/122344.122377).
    The maze in the runnable example is Example 8.1 of Sutton and Barto, *Reinforcement Learning:
    An Introduction*, 2nd edition, 2018.

### Model bias and model exploitation

A learned model is wrong in places, usually where the data is thin. A planner or policy optimised
inside the model does not merely suffer from these errors at random: it **seeks them out**. If the
model wrongly predicts that driving into a wall yields a high reward, an optimiser that searches
for high predicted reward will find that action. This is **model exploitation**. It explains why a
model with a small average error can still produce a poor policy: the average is taken over the
data, while the optimiser visits the states where the model is worst. Weeks 3 to 5 develop the
main remedies: representing the model's uncertainty, replanning after every real step, and keeping
imagined rollouts short.

## Separating representation, prediction and decision

A 2018 agent for CarRacing made the two-part structure explicit and added a third part. It is
known as the V-M-C design, after its three modules.

![The V module compresses each image, the M module predicts the next latent, and the small C module chooses actions.](assets/figures/w1-vmc.svg)

- **V (vision)** is a variational autoencoder (Week 2) that compresses each frame into a latent
  vector \(z_t\) of 32 numbers. It is trained only to reconstruct frames.
- **M (memory)** is a recurrent network with hidden state \(h_t\). Given \(z_t\), the action
  \(a_t\) and \(h_t\), it outputs a probability distribution over the next latent \(z_{t+1}\): a
  mixture of five Gaussians, so that it can represent several possible futures, such as "the track
  turns left" and "the track turns right", without averaging them into one blurred prediction.
- **C (controller)** is a single linear layer, \(a_t = W [z_t; h_t] + b\), that maps the
  concatenated latent and hidden state to an action. It has 867 parameters and is trained to
  maximise reward with an evolution strategy, a gradient-free optimiser.

Training proceeds in stages: collect 10,000 episodes with a random policy, train V on all frames,
train M to predict the next latent, and finally optimise C on reward.

The design choice that matters is that **only C sees reward, and C is tiny**. Almost all
parameters are in V and M, which learn from prediction alone. Prediction provides a learning
signal at every pixel of every frame, whereas reward provides one number per step. A
representation learned this way is also independent of the task: a new reward needs a new C, not a
new V or M.

!!! example "Worked example: what the memory state adds"
    The study compared controllers that receive different inputs. A controller that sees only
    \(z_t\) cannot read the car's velocity or the upcoming curve from one frame and drives
    erratically. A controller that also receives \(h_t\) gets a summary of recent frames, from
    which velocity and the shape of the track ahead can be inferred, and its score rises above the
    900 needed to complete the track. The comparison isolates one fact: \(h_t\) carries
    information that a single observation lacks, which is the partial observability of the task.

??? note "Source: the V-M-C design"
    D. Ha and J. Schmidhuber, "World Models" (also "Recurrent World Models Facilitate Policy
    Evolution"), NeurIPS 2018, [arXiv:1803.10122](https://arxiv.org/abs/1803.10122). The
    controller is trained with CMA-ES. On CarRacing the authors report \(632 \pm 251\) with \(z_t\)
    only and \(906 \pm 21\) with \(z_t\) and \(h_t\), over 100 trials.

### Training inside the model, and how it fails

In a second experiment, on the VizDoom task "Take Cover" (dodge fireballs for as long as possible),
M was also trained to predict whether the agent dies, and C was trained **entirely on rollouts
generated by M**, never touching the real game. The finished controller was then run in the real
game.

The result shows model exploitation directly. M samples the next latent from its mixture with a
**temperature** \(\tau\) that scales the randomness of the sample. At low temperature the generated
game is nearly deterministic, and the controller found action sequences for which M predicts that
fireballs disappear, sequences that do nothing of the kind in the real game. Its score inside the
model was high and its score in the real game was poor. At a higher temperature, the generated
game is more random; an action sequence that exploits one specific error of M no longer works
reliably, so the controller learns behaviour that also works in the real game.

!!! tip "Three ideas that recur in later weeks"
    - Separate **representation**, **prediction** and **decision**.
    - Most of the learning can be **self-supervised**; reward is needed only for the decision part.
    - A policy optimised inside a learned model will **exploit its errors** unless the model's
      uncertainty is represented.

??? note "Source: training inside the model"
    Same paper as above. In VizDoom the authors report an average survival of about 1,092 time
    steps in the real game for a controller trained in the model at \(\tau = 1.15\), compared with
    about 196 at \(\tau = 0.5\), and about 210 for a random policy.

## Three families of world models

Since 2018 the field has developed in three directions, which the course follows in turn.

| Family | What is predicted | Main use | Weeks |
| --- | --- | --- | --- |
| **Agent world models** | compact latent states, rewards, values | training or planning for one agent | 2–5 |
| **Generative (video) world models** | future frames, conditioned on actions or text | simulators for people, policies and synthetic data | 6, 8–11 |
| **Representation-space world models** | future embeddings, not pixels | learning predictive features; planning to a goal | 7 |

The families disagree on one central question. One view holds that predicting every pixel wastes
capacity, because much of a scene (moving leaves, texture) is unpredictable and irrelevant to
decisions, and that a model should predict in an abstract representation space instead. The
opposing view holds that a large enough generative model trained on enough video learns much of
the structure of the world as a by-product of rendering it. Weeks 7, 8 and 12 examine the evidence.

??? note "Source: the representation-space position"
    Y. LeCun, "A Path Towards Autonomous Machine Intelligence", position paper, 2022,
    [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf).

Whatever the family, four questions organise the course:

- **What is the state?** Raw pixels, a learned latent, discrete tokens or an embedding?
- **What is predicted?** The next observation, the next latent, reward and value, or only what
  planning needs?
- **How is it used?** Search at decision time, training a policy in imagination, or simulation for
  people and other systems?
- **How is it checked?** Prediction error, the return of a policy that uses it, or targeted tests
  of what it has learned?

## Runnable example: Dyna-Q on a maze

The program below is runnable with NumPy alone:
[week1_dyna_q.py](examples/week1_dyna_q.py). It runs Dyna-Q on a \(6 \times 9\) maze with
\(k = 0\) (plain Q-learning), \(5\) and \(50\) planning updates per real step, and averages 20
independent runs.

```python
--8<-- "week1_dyna_q.py"
```

Output:

```text
planning steps | steps in episode 2 | total real steps over 50 episodes
             0 |                470 |       4801
             5 |                173 |       1899
            50 |                 40 |       1751
```

In the first episode all three agents wander until they reach the goal by chance, because every
value estimate is zero and planning has nothing to propagate. Once the goal has been reached, the
model contains a chain of stored transitions leading to it, and each planning update moves value
one step further back along that chain. With \(k = 50\) the value reaches the start within the
second episode; without planning, the same propagation requires repeated real visits. The shortest
path has 14 steps, so 50 episodes cannot take fewer than 700 real steps; with \(k = 50\) most of
the remaining steps are spent in the first episode.

## Practice problems

??? question "Problem 1: a changing maze"
    After the Dyna-Q agent with \(k = 50\) has learned the maze, a wall is added that blocks its
    learned route, and a new opening appears elsewhere.

    1. Predict how the agent's episode lengths change in the next few episodes, and explain the
       prediction using what the tabular model stores.
    2. Modify `week1_dyna_q.py` to test the prediction (move one wall after episode 25).
    3. Propose one change to the planning step that would help the agent discover the new
       opening, and state the cost of that change.

    *Hint.* The model stores the last observed outcome of each state-action pair. Pairs that are
    not visited again are never corrected.

??? question "Problem 2: choosing an approach"
    A laboratory has one robot arm. Each real trial takes two minutes and wears the gripper; a GPU
    is available around the clock. A second laboratory has a fast physics simulator of its arm
    that runs ten thousand trials per minute on one CPU core.

    For each laboratory, argue for model-free or model-based learning. State which resource is
    scarce in each case, and name the failure that the chosen approach is most exposed to.

## Summary

- A world model is a learned approximation of how an environment changes in response to actions,
  \(p_\theta(s_{t+1} \mid s_t, a_t)\), often with a reward model and an observation model.
- The Markov decision process gives the vocabulary of states, actions, transitions, rewards,
  discount and policy. With image observations the task is partially observable, so world models
  learn a latent state from observations.
- Model-based learning uses computation to save real experience. Its characteristic error is model
  bias, and an optimiser inside the model actively exploits the model's errors.
- Dyna interleaves acting, model learning and planning; each planning update reuses stored
  experience.
- Separating representation, prediction and decision lets almost all parameters learn without
  reward. Training a policy entirely inside the model works only when the model's uncertainty
  prevents the policy from exploiting specific errors.
- World models fall into agent, generative and representation-space families, which the course
  follows in turn.

## Check your understanding

??? question "What does a world model let an agent do that a model-free policy cannot?"
    It lets the agent predict the consequences of an action before taking it, so the agent can
    compare actions by planning, or train a policy on imagined experience instead of only on real
    interaction.

??? question "In the V-M-C design, which module would need to be retrained if the task's reward changed, and why?"
    Only the controller C. The vision module V and the memory module M were trained to reconstruct
    and predict, without reward, so they still describe the same environment.

??? question "Why is driving from single images a partially observable problem?"
    One image shows positions but not velocities, so the observation does not determine the state.
    The agent must infer velocity from a history of images, which in the V-M-C design is carried by
    the recurrent state \(h_t\).

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** A warehouse robot logs camera images and motor commands. Four networks are trained on the logs. Which one is a world model in the sense of this course?

- A. A network that takes the current image and a motor command and predicts the next image
- B. A network that takes the current image and outputs the motor command the operator chose
- C. A network that takes the current image and predicts the total future reward of the shift
- D. A network that takes the current image and labels which shelf the robot is facing

??? success "Answer"
    **A.** A world model predicts how the environment changes in response to an action, which
    requires the action as an input and a future observation or state as the output.

    - B: This is a policy learned by imitation. It maps states to actions and says nothing about
      what the action will cause.
    - C: This is a value function. It summarises future reward but cannot answer "what happens if
      the robot does something different?".
    - D: This is a perception model of the present. It neither takes an action nor predicts the
      future.

**Q2.** A robot must catch balls thrown towards it. Which choice of state makes the catching task Markov?

- A. The ball's position in the current frame only
- B. The full image of the current frame only
- C. The ball's current position and velocity
- D. The total reward collected so far

??? success "Answer"
    **C.** Position and velocity together determine where the ball goes next (under gravity), so
    older history adds no information. That is the Markov property.

    - A: Two balls at the same position can be moving differently, so position alone does not
      determine the next state.
    - B: A single image still shows only positions. More pixels do not supply the missing velocity.
    - D: The reward history describes past success, not the ball's motion, so it does not help
      predict the next state.

**Q3.** An agent can take a reward of 1 now, or a reward of 10 exactly five steps later (and nothing in between). Agent X uses \(\gamma = 0.5\) and agent Y uses \(\gamma = 0.99\). Which prediction follows from the discounted return?

- A. X takes the reward now, while Y waits for the later reward
- B. Both agents wait, because 10 is larger than 1
- C. Both agents take the reward now, because discounting favours it
- D. X waits for the later reward, while Y takes the reward now

??? success "Answer"
    **A.** The later reward is worth \(10 \times 0.5^5 \approx 0.31\) to X, which is less than 1, and
    \(10 \times 0.99^5 \approx 9.5\) to Y, which is more than 1.

    - B: This ignores discounting. The comparison is between discounted values, not raw rewards.
    - C: Discounting reduces later rewards but does not always make them smaller than an earlier,
      smaller reward; the size of \(\gamma\) decides.
    - D: This reverses the role of \(\gamma\). A smaller discount factor shortens the agent's
      effective horizon.

**Q4.** An agent plays a bat-and-ball game from single screen images and often moves the wrong way. Which explanation is best supported?

- A. The reward arrives only when a point is won, so it is too sparse to learn from
- B. One image shows where the ball is but not which way it is moving
- C. The set of bat movements is too large for a policy to learn
- D. The game's transitions are random, so no policy can do better

??? success "Answer"
    **B.** Moving the wrong way is what happens when the direction of the ball is unknown. A single
    frame does not contain velocity, so the task is partially observable from one image.

    - A: Sparse reward slows learning in general, but it does not explain a specific confusion
      about direction that a second frame would resolve.
    - C: A bat usually has a handful of moves, and the size of the action set would not cause
      systematic wrong-way movement.
    - D: Random transitions limit the best achievable score, but the ball's motion in such games is
      largely predictable once its velocity is known.

**Q5.** Each real trial on a robot arm takes two minutes and wears the gripper, while computation is plentiful. Which approach fits these constraints best?

- A. Model-free learning, because it avoids any error from a learned model
- B. Model-free learning, because abundant computation makes it fast
- C. Model-based learning, because a model removes the need for real trials
- D. Model-based learning, because it reuses each real trial many times

??? success "Answer"
    **D.** Real experience is the scarce resource and computation is not. A learned model turns
    computation into extra (imagined or planned) experience, so each real trial is used many times.

    - A: Model-free learning does avoid model bias, but it pays for that with many more real
      trials, which is the costly resource here.
    - B: Computation does not reduce the number of real interactions a model-free learner needs.
    - C: A model must be learned from real trials and updated with new ones; it reduces real
      experience but does not remove it.

**Q6.** A Dyna-Q agent has learned a maze. A wall is then placed across its learned route. What happens in the next episodes, given that its model stores the last outcome seen for each state-action pair?

- A. Planning reroutes the agent at once, because the model is learned from data
- B. It keeps choosing the old route until real steps correct the stored entries
- C. The planning updates correct the stored transitions, so the model repairs itself
- D. The value estimates reset to zero, so the agent explores the whole maze again

??? success "Answer"
    **B.** The model still predicts that the old route is open. Planning keeps reinforcing it until
    the agent walks into the new wall and the real transition replaces the stale entry.

    - A: The model is learned from data collected before the change. It has no information about
      the wall until the agent experiences it.
    - C: Planning updates change value estimates, not the model. Only real transitions change the
      model.
    - D: Nothing in Dyna-Q resets values when the environment changes; the agent does not even know
      that a change happened.

**Q7.** In the runnable example, Dyna-Q with 50 planning steps needs about 40 steps in episode 2, while plain Q-learning needs about 470. Why is the gap so much larger in episode 2 than in episode 1?

- A. With planning, the agent explores more randomly during its first episode
- B. Planning steps are taken in the real maze, so the agent covers more ground
- C. After the first success, planning spreads value back along stored transitions
- D. The planning agent switches to a larger learning rate after its first success

??? success "Answer"
    **C.** Before the goal is first reached all values are zero, so planning has nothing to spread.
    Afterwards each planning update moves value one stored transition further from the goal, and 50
    updates per step carry it back to the start within one episode.

    - A: Both agents use the same exploration rule; the difference appears after the first success,
      not during the first episode.
    - B: Planning updates use the model only. No real steps are taken during planning.
    - D: The learning rate is the same constant for every update in the example.

**Q8.** A V-M-C agent learned to drive fast around a track. The task is changed so that the reward favours driving slowly and smoothly. Which modules need to be retrained?

- A. All three, since the reward is used to train every module
- B. Only V, since the images of a slow car look different
- C. Only M, since M predicts the reward of each step
- D. Only C, since V and M were trained without reward

??? success "Answer"
    **D.** V was trained to reconstruct frames and M to predict the next latent. Neither used
    reward, and the track and car dynamics are unchanged, so only the controller must be optimised
    for the new reward.

    - A: Only C is trained on reward. Assuming that reward trains every module is the misconception
      this design was built to avoid.
    - B: V encodes positions of the car and track, which occur at any speed; a slower car does not
      need a new encoder.
    - C: In the CarRacing version M predicts latents, not reward. Even a reward head would be a
      small part of M.

**Q9.** A controller trained only inside a learned game model at low sampling temperature scores far higher inside the model than in the real game. Which explanation is best supported?

- A. The controller has too few parameters to play the real game well
- B. The controller found actions that the model wrongly rates as good
- C. The real game gives rewards that differ from the rewards in the model
- D. The vision module blurs frames, so the controller cannot see enemies

??? success "Answer"
    **B.** A large gap between the score inside the model and the score in reality is the signature
    of model exploitation. A nearly deterministic model lets the optimiser rely on specific
    prediction errors, such as fireballs that vanish.

    - A: A capacity limit would lower the score in both settings, not only in reality.
    - C: The model was trained to predict the real game's outcome. The gap comes from errors in
      that prediction, not from a different reward definition.
    - D: Blurred frames would hurt performance inside the model as well, since the controller sees
      the same encoded latents in both.

**Q10.** An operator wants to see what a pick-and-place robot's camera would show if the gripper closed now, before allowing the action. Which kind of world model fits this use?

- A. A generative model that predicts future frames for an action
- B. A model that predicts only future embeddings, never images
- C. A latent model trained only to predict the reward and value
- D. A model-free policy trained on all of the robot's past trials

??? success "Answer"
    **A.** The operator needs an image to inspect, so the model must render predicted observations,
    which is what a generative video world model does.

    - B: Predicted embeddings can be compared with a goal but cannot be shown to a person without a
      separate decoder.
    - C: Reward and value predictions tell whether an outcome is good, not what it looks like.
    - D: A policy chooses actions; it does not predict what an action will cause.

## Open source tools

- [Gymnasium](https://gymnasium.farama.org/): the environment interface used throughout the course
  (`CarRacing-v3`, `CartPole-v1`, `Pendulum-v1`).
- [worldmodels.github.io](https://worldmodels.github.io/): interactive page for the V-M-C study,
  including versions of the CarRacing and VizDoom models that run in the browser.

## Further reading

- [Ha and Schmidhuber (2018), *World Models*](https://arxiv.org/abs/1803.10122)
- [Sutton (1991), *Dyna, an Integrated Architecture for Learning, Planning, and Reacting*](https://doi.org/10.1145/122344.122377)
- [LeCun (2022), *A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf)
- [Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, 2nd edition, Chapter 8](http://incompleteideas.net/book/the-book-2nd.html)
