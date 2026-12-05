# Week 1: What Is a World Model?

## Learning objectives

By the end of this week, you should be able to:

- Define a world model as a learned transition model \(p(s' \mid s, a)\), optionally with reward and observation models.
- Explain the trade-offs of model-based versus model-free RL: sample efficiency, compounding error and compute.
- Describe the V-M-C (vision, memory, controller) decomposition.


## Scope and prerequisites

Basic probability (conditional distributions) and the idea of a neural network trained by gradient
descent. No reinforcement learning (RL) background is assumed this week: we introduce only the
vocabulary needed to talk about agents and environments. Week 3 gives a fuller RL primer.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Why predict the world? Mental models, planning and sample efficiency |
| 20 min | Agents, environments and Markov decision processes |
| 20 min | Model-free versus model-based RL; Sutton's Dyna |
| 25 min | Case study: World Models (V-M-C) on CarRacing |
| 10 min | The modern landscape: agent, video and representation-space world models |


## Why predict the world? Mental models, planning and sample efficiency

Before you cross a busy road you do not step out and see what happens. You imagine the cars moving,
estimate whether you can reach the other side in time, and only then act. You are running an
internal simulation of the world and using it to choose an action. The psychologist Kenneth Craik
proposed in 1943 that minds carry a "small-scale model" of external reality and of their own
possible actions, which lets them try out alternatives before committing to one. The systems
engineer Jay Forrester put it more bluntly: "The image of the world around us, which we carry in our
head, is just a model."

A **world model**, in machine learning, is a learned version of that idea: a model, fitted to data,
that predicts how an environment will change in response to an agent's actions. Throughout the
course we use the following working definition.

!!! note "Working definition"
    A world model is a learned approximation \(p_\theta(s_{t+1} \mid s_t, a_t)\) of an environment's
    transition dynamics. It is often paired with a **reward model** \(r_\theta(s_t, a_t)\) and, when
    the agent sees raw observations such as images instead of the true state, an **observation
    model** that maps between observations \(o_t\) and a compact internal state.

Why would an agent want one? Three reasons recur all semester.

1. **Planning.** With a model, an agent can ask "what happens if I do \(a\)?" and compare several
   answers before acting, as a chess player does when looking a few moves ahead.
2. **Sample efficiency.** Real interaction is often slow, expensive or dangerous (a physical robot,
   a car on a road, a patient). If a model can generate plausible experience, the agent can learn
   from imagined data and needs far fewer real trials.
3. **Generalisation and understanding.** A model that captures how the world works, not just which
   action scored well last time, can in principle transfer to new goals in the same world. Whether
   today's models actually achieve this is a question we return to in Week 12.

The term "world model" now covers a wide family of systems: small networks that predict the next
state of a simulated robot, large video generators that render a playable game frame by frame, and
models that predict abstract representations instead of pixels. What unites them is the
prediction of **what comes next, conditioned on what is done**.


## Agents, environments and Markov decision processes

To make the definition precise we need the standard language of sequential decision-making.

An **agent** interacts with an **environment** in discrete time steps \(t = 0, 1, 2, \dots\). At
each step the agent observes the state \(s_t\), chooses an action \(a_t\), receives a scalar
reward \(r_t\), and the environment moves to a new state \(s_{t+1}\).

This loop is formalised as a **Markov decision process** (MDP), a tuple \((\mathcal{S}, \mathcal{A}, P, R, \gamma)\):

| Symbol | Meaning |
| --- | --- |
| \(\mathcal{S}\) | set of states |
| \(\mathcal{A}\) | set of actions |
| \(P(s' \mid s, a)\) | transition probability: the true dynamics of the world |
| \(R(s, a)\) | expected immediate reward |
| \(\gamma \in [0, 1)\) | discount factor that weighs future rewards less than immediate ones |

The **Markov property** says the next state depends only on the current state and action, not on
the rest of the history:

\[
    P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0) = P(s_{t+1} \mid s_t, a_t).
\]

The agent's behaviour is a **policy** \(\pi(a \mid s)\), and its goal is to maximise the expected
**discounted return**

\[
    J(\pi) = \mathbb{E}_{\pi, P}\left[\sum_{t=0}^{\infty} \gamma^t r_t\right].
\]

In this language a world model is simply a learned estimate \(\hat P\) of \(P\), possibly with a
learned \(\hat R\). The true \(P\) is unknown to the agent; it can only sample from it by acting.

!!! example "Worked example: CarRacing"
    In Gymnasium's `CarRacing-v3` the agent sees a \(96 \times 96\) RGB top-down image of a car on a
    randomly generated track. The action is a 3-vector (steering, gas, brake). The reward is
    \(-0.1\) per frame plus \(+1000/N\) for each of the \(N\) track tiles visited, so driving fast
    around the whole track earns about 900. A world model for this task must predict the next
    image (or a compressed summary of it) given the current one and the steering command.

**Observations versus states.** In CarRacing the agent does not receive the true state (car
position, velocity, track geometry) as numbers; it sees pixels. A single frame does not even show
the car's velocity. Formally this is a **partially observable** MDP (POMDP): the agent receives an
observation \(o_t\) generated from the hidden state, and must infer what it needs from the history
of observations. This is why most world models in this course contain two parts: an encoder that
compresses observations into a latent state, and a dynamics model that predicts how that latent
state evolves. Week 2 makes this precise.


## Model-free versus model-based RL; Sutton's Dyna

There are two broad ways to learn a good policy.

**Model-free RL** learns a policy or value function directly from real experience, without ever
representing \(P\). Q-learning, DQN, policy gradient and PPO are model-free. They are simple and
make no assumptions about the dynamics, but they typically need a very large number of environment
interactions.

**Model-based RL** first learns a model \(\hat P\) (and \(\hat R\)) from experience, then uses it,
either to **plan** (search over action sequences in the model) or to **generate synthetic
experience** that trains a policy.

| | Model-free | Model-based |
| --- | --- | --- |
| What is learned | Policy and/or value function | Dynamics (and reward) model, plus a policy, value or planner |
| Real samples needed | Many | Usually far fewer |
| Compute per real step | Low | Higher: model training, planning or imagined rollouts |
| Main failure mode | Slow learning, high variance | **Model bias**: the policy exploits model errors |
| Reusing knowledge for a new reward | Hard | Easier: the dynamics are shared |

The central risk of model-based RL is **compounding error**. A one-step model with a small error
\(\epsilon\) per step is fed its own predictions during a multi-step rollout, so errors feed back
and grow with the horizon. A policy optimised inside an imperfect model will also seek out places
where the model is wrong in its favour, a phenomenon called **model exploitation**. Much of Weeks
3–5 is about techniques that keep these problems under control.

### Dyna: learning, planning and acting in one loop

Richard Sutton's **Dyna** architecture (1991) is the simplest complete model-based agent and the
ancestor of many modern ones. It interleaves three processes:

1. **Act** in the real environment and observe \((s, a, r, s')\).
2. **Learn** from that real transition: update the value function (direct RL) *and* update the
   model.
3. **Plan**: sample \(k\) previously seen state-action pairs, ask the model what happens, and apply
   the same value update to these simulated transitions.

The planning step costs only computation, so with \(k\) planning steps per real step the agent
squeezes much more learning out of each real interaction.

```python
import random
from collections import defaultdict

Q = defaultdict(float)          # Q[(s, a)]
model = {}                      # model[(s, a)] = (r, s_next)  (deterministic world)

def q_update(s, a, r, s2, actions, alpha=0.1, gamma=0.95):
    best_next = max(Q[(s2, b)] for b in actions)
    Q[(s, a)] += alpha * (r + gamma * best_next - Q[(s, a)])

def dyna_q_step(env, s, actions, k=10, eps=0.1):
    a = random.choice(actions) if random.random() < eps else max(actions, key=lambda b: Q[(s, b)])
    s2, r = env.step(s, a)                    # 1. act in the real world
    q_update(s, a, r, s2, actions)            # 2a. direct RL
    model[(s, a)] = (r, s2)                   # 2b. model learning
    for _ in range(k):                        # 3. planning with the model
        (ps, pa), (pr, ps2) = random.choice(list(model.items()))
        q_update(ps, pa, pr, ps2, actions)
    return s2
```

On a small grid-world maze, Sutton and Barto (*Reinforcement Learning: An Introduction*, Chapter 8)
show that Dyna-Q with even a few planning steps per real step finds the goal in a small fraction of
the episodes that plain Q-learning needs. The tabular model above is exact for a deterministic
world. The research question for this course is what replaces the lookup table when states are
images, dynamics are stochastic, and the world is too large to enumerate.


## Case study: World Models (V-M-C) on CarRacing

Ha and Schmidhuber's 2018 paper *World Models* revived the term and showed that a compact learned
model can be used to train a controller for a pixel-based task. Its architecture has three
components.

```text
         o_t (96x96 image)
              │
         ┌────▼────┐
         │  V: VAE │  encoder: image → latent z_t (32-d)
         └────┬────┘
              │ z_t
   ┌──────────▼───────────┐
   │  M: MDN-RNN (LSTM)   │  predicts p(z_{t+1} | a_t, z_t, h_t)
   └──────────┬───────────┘
              │ h_t
         ┌────▼────┐
         │  C      │  a_t = W_c [z_t, h_t] + b_c
         └─────────┘
```

- **V (vision)** is a variational autoencoder (VAE) that compresses each frame into a 32-dimensional
  latent vector \(z_t\). It is trained only to reconstruct frames. (VAEs are the main topic of
  Week 2.)
- **M (memory)** is a recurrent network (an LSTM with 256 hidden units) with a **mixture density
  network** output. Given \(z_t\), the action \(a_t\) and its hidden state \(h_t\), it outputs a
  mixture of 5 Gaussians for the next latent \(z_{t+1}\). The mixture lets it represent several
  possible futures, for example "the track turns left" or "the track turns right".
- **C (controller)** is deliberately tiny: a single linear layer
  \(a_t = W_c [z_t; h_t] + b_c\) with 867 parameters, trained with the evolution strategy CMA-ES to
  maximise reward.

Training happens in stages:

1. Collect 10,000 rollouts with a random policy.
2. Train V on all collected frames.
3. Train M to predict \(z_{t+1}\) from \((z_t, a_t, h_t)\).
4. Optimise C with CMA-ES, using reward from the environment.

The key design choice is that **only C sees reward**, and C is small. Almost all of the parameters
live in V and M, which learn from prediction alone and need no reward signal.

**Results.** With V alone (a linear controller on \(z_t\)) the agent scores \(632 \pm 251\) on
CarRacing. Adding M's hidden state \(h_t\), which summarises the past and encodes expectations about
the future, raises this to \(906 \pm 21\) over 100 trials, above the 900 threshold Gym used for
"solved". The memory state gives the controller information a single frame cannot, such as
velocity and the upcoming shape of the track.

**Learning inside the dream.** In a second experiment (VizDoom "Take Cover", where the agent must
dodge fireballs) the controller is trained *entirely inside M*: M also predicts whether the agent
dies, and C is optimised on rollouts that M generates, never touching the real game. The paper
found that the controller learned to exploit flaws in the model, for example finding action
sequences that made fireballs disappear in the dream. Raising the sampling **temperature** \(\tau\)
of M's mixture output made the dream more random and harder to exploit; at \(\tau = 1.15\) the
dream-trained policy survived about 1,092 steps on average in the real game, compared with about
196 steps at \(\tau = 0.5\), where it had learned to exploit a too-predictable dream.

!!! tip "Takeaways from the case study"
    - Separate **representation** (V), **prediction** (M) and **decision** (C).
    - Most learning can be self-supervised; reward is only needed for the small decision part.
    - A policy trained in a learned model will exploit its errors unless you add uncertainty.
    These three ideas reappear in Dreamer (Week 4), MuZero (Week 5) and the generative models of
    Weeks 6–10.


## The modern landscape: agent, video and representation-space world models

Since 2018 the field has branched in three directions. This course follows them in order.

| Family | What it predicts | Main use | Examples (week) |
| --- | --- | --- | --- |
| **Agent world models** | Compact latent states, rewards, values | Training or planning for a specific agent | PETS, MBPO (3); Dreamer (4); MuZero, TD-MPC (5) |
| **Video (generative) world models** | Future frames, conditioned on actions or text | General-purpose simulators, playable environments, synthetic data | IRIS, DIAMOND (6); UniSim (8); Genie, GameNGen (9); Cosmos (10) |
| **Representation-space world models** | Future *embeddings*, not pixels | Learning abstract, predictive features; planning | I-JEPA, V-JEPA 2, DINO-WM (7) |

LeCun's 2022 position paper *A Path Towards Autonomous Machine Intelligence* argues that
predicting every pixel is wasteful because much of the world is unpredictable detail (leaves
moving, textures), and proposes predicting in an abstract representation space instead. The video
world model camp argues the opposite: large generative models trained on enough video may learn
much of physics as a by-product of rendering it. Weeks 7, 8 and 12 examine this debate with
evidence.

Regardless of family, the same questions recur and give the course its threads:

- **What is the state?** Raw pixels, a learned latent, discrete tokens or an embedding?
- **What is predicted?** Next observation, next latent, reward, value, or only what planning needs?
- **How is it used?** Planning by search, training a policy in imagination, or as a simulator for
  humans and other systems?
- **How do we know it is right?** Prediction error, downstream task reward, or tests of physical
  understanding?


## Key equation

A world model approximates the environment's transition distribution

\[
    p_\theta(s_{t+1} \mid s_t, a_t) \approx p(s_{t+1} \mid s_t, a_t),
\]

so that an agent can ask "what happens if I take action \(a_t\)?" without acting in the real
environment. Rolling the model forward under a policy gives an imagined trajectory with
probability

\[
    p_\theta(s_{1:H} \mid s_0, \pi) = \prod_{t=0}^{H-1} \pi(a_t \mid s_t)\, p_\theta(s_{t+1} \mid s_t, a_t),
\]

and any per-step error in \(p_\theta\) is compounded across the \(H\) factors.


## Code sketch

The environment loop below is the interface every agent in this course uses. A model-based agent
replaces `env.step` with a learned model when it wants to imagine.

```python
import gymnasium as gym   # pip install "gymnasium[box2d]"

env = gym.make("CarRacing-v3")
obs, info = env.reset(seed=0)
dataset = []
for t in range(1000):
    action = env.action_space.sample()                 # random policy, as in step 1 of V-M-C
    next_obs, reward, terminated, truncated, info = env.step(action)
    dataset.append((obs, action, reward, next_obs))    # transitions to train V and M
    obs = next_obs
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```


## Open source tools

- [Gymnasium](https://gymnasium.farama.org/): environments used throughout the course (`CarRacing-v3`, `CartPole`).
- [worldmodels.github.io](https://worldmodels.github.io/): interactive demo page for the World Models paper, including a playable "dream" of CarRacing and VizDoom running in the browser.


## Summary

- A world model is a learned approximation of how the environment changes in response to actions,
  \(p_\theta(s_{t+1} \mid s_t, a_t)\), often with reward and observation models.
- The MDP gives the vocabulary: states, actions, transition probabilities, rewards, discount and
  policy. With image observations the problem becomes partially observable, so world models
  usually learn a latent state.
- Model-based RL trades extra computation for fewer real interactions, but suffers from model bias,
  compounding error and model exploitation.
- Dyna interleaves acting, model learning and planning, and is the template for many modern agents.
- The 2018 World Models paper splits the agent into V (VAE), M (MDN-RNN) and C (a small linear
  controller), trains V and M without reward, and shows both the promise and the exploitation risk
  of training in a dream.
- Modern world models fall into agent, video and representation-space families, which the rest of
  the course follows in turn.


## Check your understanding

??? question "What does a world model let an agent do that a model-free policy cannot?"
    It lets the agent simulate the consequences of actions before taking them, so it can plan or train its policy on imagined experience instead of only real interactions.

??? question "In the V-M-C design, which component is trained with reward?"
    Only the small controller C. The vision model V and memory model M are trained without reward, by reconstruction and next-latent prediction.

??? question "Why is CarRacing from pixels a partially observable problem?"
    A single frame does not show quantities such as the car's velocity, so the agent must infer them from a history of frames. In V-M-C, the hidden state of M carries this history.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** Which of the following best describes a world model in the sense used in this course?

- A. A policy network that maps observations directly to actions
- B. A learned model that predicts how the environment's state changes in response to an action
- C. A value function that predicts the expected return from each state
- D. A dataset of real transitions collected by an agent

??? success "Answer"
    **B.** A world model approximates \(p(s_{t+1} \mid s_t, a_t)\). A policy (A) and a value
    function (C) are what model-free methods learn; a dataset (D) is what a world model is trained
    on, not the model itself.

**Q2.** The Markov property states that:

- A. The reward depends only on the action, not the state
- B. The policy must be deterministic
- C. Given the current state and action, the next state is independent of the earlier history
- D. The environment's transitions are deterministic

??? success "Answer"
    **C.** \(P(s_{t+1} \mid s_t, a_t, s_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t)\). The property
    allows stochastic transitions (so D is wrong) and says nothing about the form of the reward (A)
    or the policy (B).

**Q3.** What role does the discount factor \(\gamma \in [0, 1)\) play in the return \(\sum_t \gamma^t r_t\)?

- A. It weights rewards further in the future less than immediate rewards and keeps the infinite sum finite
- B. It sets the probability that the episode ends at each step, which is its only interpretation
- C. It scales the learning rate of the value function
- D. It controls how much exploration the policy does

??? success "Answer"
    **A.** With bounded rewards and \(\gamma < 1\) the discounted sum converges, and later rewards
    count less. A probability-of-termination reading is one *possible* interpretation, but not the
    only one (B). It is unrelated to learning rates (C) or exploration (D).

**Q4.** An agent sees only \(96 \times 96\) images in CarRacing and cannot read the car's velocity from a single frame. Formally, this makes the task:

- A. A deterministic MDP
- B. A bandit problem
- C. A supervised learning problem
- D. A partially observable MDP

??? success "Answer"
    **D.** The observation does not determine the full state, so the problem is partially
    observable. A bandit (B) has no state transitions; nothing in the task makes it deterministic
    (A) or turns it into labelled supervised learning (C).

**Q5.** Compared with model-free RL, model-based RL usually:

- A. Needs more real environment interactions but less computation
- B. Needs fewer real environment interactions but more computation per real step
- C. Needs the same number of interactions but cannot handle stochastic environments
- D. Avoids any risk of bias because the model is learned from real data

??? success "Answer"
    **B.** The model lets the agent learn from imagined or planned experience, saving real samples
    at the cost of training the model and planning. Stochastic environments can be modelled (C), and
    learned models do introduce bias (D).

**Q6.** A one-step dynamics model has a small prediction error. Why can a 50-step rollout from it be very inaccurate?

- A. Each prediction is fed back as the next input, so errors accumulate over the horizon
- B. The model is retrained after every step of the rollout
- C. Discounting multiplies the error by \(\gamma^{50}\)
- D. Rollouts always use a random policy

??? success "Answer"
    **A.** This is compounding error: the model is evaluated on its own (slightly wrong) outputs,
    which drift away from the data it was trained on. Discounting (C) shrinks, rather than grows,
    later terms, and the other options do not describe how rollouts work.

**Q7.** In Dyna-Q, what happens during the planning step?

- A. The agent takes extra actions in the real environment
- B. The agent retrains its model from scratch
- C. The agent performs a tree search to choose the next real action
- D. The agent applies Q-learning updates to transitions simulated by its learned model

??? success "Answer"
    **D.** Planning in Dyna means replaying model-generated transitions through the same value
    update used for real ones. No real actions are taken (A), the model is updated incrementally
    (B), and Dyna-Q does not do tree search (C).

**Q8.** In Ha and Schmidhuber's V-M-C architecture, which component is the only one trained using the reward signal?

- A. V, the variational autoencoder
- B. M, the MDN-RNN
- C. C, the controller
- D. All three are trained end-to-end on reward

??? success "Answer"
    **C.** C is a small linear map trained with CMA-ES on reward. V is trained by reconstruction
    and M by next-latent prediction, neither of which needs reward.

**Q9.** Why does M in the World Models paper output a mixture of Gaussians over \(z_{t+1}\) rather than a single prediction?

- A. To reduce the number of parameters in the controller
- B. To represent several distinct possible futures, such as different track turns or enemy actions
- C. Because a VAE latent can only be decoded from a mixture distribution
- D. To make CMA-ES converge faster

??? success "Answer"
    **B.** A mixture density network can put probability on several modes, which a single Gaussian
    or point prediction would average into an unrealistic blur. The other options are unrelated to
    why a mixture is used.

**Q10.** When the World Models controller was trained entirely inside the learned VizDoom model, raising the sampling temperature \(\tau\) improved performance in the real game. What is the best explanation?

- A. A higher temperature makes the dream more stochastic, so the controller cannot rely on exploiting the model's specific errors
- B. A higher temperature makes the VAE reconstructions sharper
- C. A higher temperature reduces the compute needed per rollout
- D. A higher temperature turns off the memory model

??? success "Answer"
    **A.** At low temperature the dream was too predictable and the controller learned tricks that
    worked only in the model. Extra randomness makes those exploits unreliable, so the controller
    learns behaviour that transfers. Temperature affects M's sampling, not VAE sharpness (B),
    compute (C) or whether M is used (D).


## Further reading

- [Ha and Schmidhuber (2018), *World Models*](https://arxiv.org/abs/1803.10122)
- [Sutton (1991), *Dyna, an Integrated Architecture for Learning, Planning, and Reacting*](https://doi.org/10.1145/122344.122377)
- [LeCun (2022), *A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf)
- [Sutton and Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed., Chapter 8 (free online)](http://incompleteideas.net/book/the-book-2nd.html)
