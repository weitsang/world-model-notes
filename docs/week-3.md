# Week 3: RL Primer and Learning Dynamics Models for Control

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- State the MDP objective and the Bellman equation for \(V^\pi\) and \(Q^\pi\), and say what an actor and a critic each learn.
- Implement MPC with the cross-entropy method (CEM) on top of a learned dynamics model.
- Explain why probabilistic ensembles reduce model exploitation.
- Explain the MBPO argument for short branched rollouts and compounding model error.


## Scope and prerequisites

Week 2. No prior RL course is assumed; the primer at the start of the lecture covers what later weeks need.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | RL primer: MDPs, returns, value functions, Bellman equations, policy gradient and actor-critic |
| 10 min | Learning a one-step dynamics model from transitions |
| 20 min | Aleatoric versus epistemic uncertainty; probabilistic ensembles (PETS) |
| 20 min | Model-predictive control with CEM |
| 20 min | MBPO: branched rollouts and compounding model error |


## RL primer: MDPs, returns, value functions, Bellman equations, policy gradient and actor-critic

*To be written.*

## Learning a one-step dynamics model from transitions

*To be written.*

## Aleatoric versus epistemic uncertainty; probabilistic ensembles (PETS)

*To be written.*

## Model-predictive control with CEM

*To be written.*

## MBPO: branched rollouts and compounding model error

*To be written.*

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
        returns = model.predicted_returns(state, actions)
        elite = actions[returns.topk(k).indices]
        mean, std = elite.mean(0), elite.std(0)
    return mean[0]  # execute the first action, then replan
```


## Open source tools

- [MBRL-Lib](https://github.com/facebookresearch/mbrl-lib): PETS and MBPO implementations.
- [Gymnasium MuJoCo tasks](https://gymnasium.farama.org/environments/mujoco/): `HalfCheetah`, and `Pendulum` for CPU-friendly worked examples.


## Summary

*To be written.*


## Check your understanding

??? question "Why does CEM execute only the first planned action?"
    Replanning after every step corrects for model errors and new observations, which is the receding-horizon idea of model-predictive control.

??? question "Why does MBPO keep model rollouts short?"
    Model error compounds with rollout length; short rollouts branched from real states keep the generated data close to reality.


## Further reading

- [Chua et al. (2018), *Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models* (PETS)](https://arxiv.org/abs/1805.12114)
- [Janner et al. (2019), *When to Trust Your Model: Model-Based Policy Optimization* (MBPO)](https://arxiv.org/abs/1906.08253)
- [Pineda et al. (2021), *MBRL-Lib: A Modular Library for Model-based Reinforcement Learning*](https://arxiv.org/abs/2104.10159)
