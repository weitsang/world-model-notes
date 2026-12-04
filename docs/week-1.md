# Week 1: What Is a World Model?

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Define a world model as a learned transition model \(p(s' \mid s, a)\), optionally with reward and observation models.
- Explain the trade-offs of model-based versus model-free RL: sample efficiency, compounding error and compute.
- Describe the V-M-C (vision, memory, controller) decomposition.


## Scope and prerequisites

Basic probability (conditional distributions) and the idea of a neural network trained by gradient descent.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Why predict the world? Mental models, planning and sample efficiency |
| 20 min | Agents, environments and Markov decision processes |
| 20 min | Model-free versus model-based RL; Sutton's Dyna |
| 25 min | Case study: World Models (V-M-C) on CarRacing |
| 10 min | The modern landscape: agent, video and representation-space world models |


## Why predict the world? Mental models, planning and sample efficiency

*To be written.*

## Agents, environments and Markov decision processes

*To be written.*

## Model-free versus model-based RL; Sutton's Dyna

*To be written.*

## Case study: World Models (V-M-C) on CarRacing

*To be written.*

## The modern landscape: agent, video and representation-space world models

*To be written.*

## Key equation

A world model approximates the environment's transition distribution

\[
    p_\theta(s_{t+1} \mid s_t, a_t) \approx p(s_{t+1} \mid s_t, a_t),
\]

so that an agent can ask "what happens if I take action \(a_t\)?" without acting in the real
environment.


## Code sketch

```python
import gymnasium as gym

env = gym.make("CarRacing-v3")
obs, info = env.reset(seed=0)
for t in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
env.close()
```


## Open source tools

- [Gymnasium](https://gymnasium.farama.org/): environments used throughout the course (`CarRacing-v3`, `CartPole`).
- [worldmodels.github.io](https://worldmodels.github.io/): interactive demo page for the World Models paper.


## Summary

*To be written.*


## Check your understanding

??? question "What does a world model let an agent do that a model-free policy cannot?"
    It lets the agent simulate the consequences of actions before taking them, so it can plan or train its policy on imagined experience instead of only real interactions.

??? question "In the V-M-C design, which component is trained with reward?"
    Only the small controller C. The vision model V and memory model M are trained without reward, by reconstruction and next-latent prediction.


## Further reading

- [Ha and Schmidhuber (2018), *World Models*](https://arxiv.org/abs/1803.10122)
- [Sutton (1991), *Dyna, an Integrated Architecture for Learning, Planning, and Reacting*](https://doi.org/10.1145/122344.122377)
- [LeCun (2022), *A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf)
