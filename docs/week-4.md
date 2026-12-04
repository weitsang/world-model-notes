# Week 4: Learning Behaviours in Imagination: The Dreamer Family

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Trace the full Dreamer loop: collect data, train the world model, imagine, train the actor-critic.
- Explain how gradients flow through imagined rollouts.
- Identify the robustness tricks in DreamerV3 and why they matter for fixed hyperparameters.


## Scope and prerequisites

Week 2 RSSM; basic policy gradient and value functions.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Recap: RSSM; why learn a policy instead of planning with CEM |
| 25 min | Imagination rollouts, lambda-returns, actor and critic losses |
| 20 min | DreamerV2: categorical latents and KL balancing |
| 20 min | DreamerV3: symlog, free bits and fixed hyperparameters across domains |
| 10 min | Demo: DreamerV3 training curves |


## Recap: RSSM; why learn a policy instead of planning with CEM

*To be written.*

## Imagination rollouts, lambda-returns, actor and critic losses

*To be written.*

## DreamerV2: categorical latents and KL balancing

*To be written.*

## DreamerV3: symlog, free bits and fixed hyperparameters across domains

*To be written.*

## Demo: DreamerV3 training curves

*To be written.*

## Key equation

The \(\lambda\)-return mixes multi-step bootstrapped targets:

\[
    V^\lambda_t = r_t + \gamma \left[(1-\lambda)\, v(s_{t+1}) + \lambda\, V^\lambda_{t+1}\right],
    \qquad V^\lambda_H = v(s_H).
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


## Open source tools

- [DreamerV3 (official, JAX)](https://github.com/danijar/dreamerv3): community PyTorch ports also exist.


## Summary

*To be written.*


## Check your understanding

??? question "Why can Dreamer backpropagate value gradients through imagined trajectories?"
    Imagination happens inside a differentiable model, so the return of an imagined trajectory is a differentiable function of the policy's actions (for continuous actions).

??? question "What problem does the symlog transform address?"
    Rewards and observations vary in scale by orders of magnitude across domains. Symlog compresses large values so a single set of hyperparameters works everywhere.


## Further reading

- [Hafner et al. (2019), *Dream to Control: Learning Behaviors by Latent Imagination*](https://arxiv.org/abs/1912.01603)
- [Hafner et al. (2020), *Mastering Atari with Discrete World Models* (DreamerV2)](https://arxiv.org/abs/2010.02193)
- [Hafner et al. (2023), *Mastering Diverse Domains through World Models* (DreamerV3)](https://arxiv.org/abs/2301.04104)
