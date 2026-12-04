# Week 12: Do World Models Understand the World? Evaluation and Open Problems

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Distinguish in-distribution, out-of-distribution and combinatorial generalisation for world models.
- Critically evaluate claims that a model understands physics.
- Explain how an LLM can serve as a world model inside a planner (MCTS over reasoning steps).


## Scope and prerequisites

All previous weeks.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | Generalisation: in-distribution, out-of-distribution, combinatorial |
| 20 min | Physics benchmarks: PhyWorld and Physics-IQ |
| 20 min | Language models as world models: Reasoning via Planning (RAP) |
| 15 min | Open problems: long-horizon consistency, causality, compute, safety |
| 15 min | Course wrap-up: a taxonomy of world models |


## Generalisation: in-distribution, out-of-distribution, combinatorial

*To be written.*

## Physics benchmarks: PhyWorld and Physics-IQ

*To be written.*

## Language models as world models: Reasoning via Planning (RAP)

*To be written.*

## Open problems: long-horizon consistency, causality, compute, safety

*To be written.*

## Course wrap-up: a taxonomy of world models

*To be written.*

## Key equation

The Fréchet distance between Gaussian fits of real and generated feature statistics is

\[
    d^2 = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|^2
      + \operatorname{tr}\!\left(\Sigma_r + \Sigma_g - 2\,(\Sigma_r \Sigma_g)^{1/2}\right),
\]

used by FID for images and FVD for video. It measures visual realism, not physical correctness.


## Code sketch

```python
# Template: evaluate a world model by downstream return, not only by pixels
def evaluate_in_real_env(policy, env, episodes=10):
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done, total = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            total += r
            done = term or trunc
        returns.append(total)
    return sum(returns) / len(returns)
```


## Open source tools

- [PhyWorld](https://phyworld.github.io): project page for physical-law generalisation tests.
- [Physics-IQ benchmark](https://arxiv.org/abs/2501.09038): code linked from the paper, to evaluate an open video model.


## Summary

*To be written.*


## Check your understanding

??? question "Why can a low FVD score coexist with a poor world model?"
    FVD measures distributional visual realism. A model can produce realistic-looking frames that violate physics or ignore actions.

??? question "What does combinatorial generalisation test that out-of-distribution tests do not?"
    Whether the model can handle new combinations of familiar elements, such as known objects in an unseen arrangement, rather than entirely unseen values.


## Further reading

- [Kang et al. (2024), *How Far is Video Generation from World Model: A Physical Law Perspective*](https://arxiv.org/abs/2411.02385)
- [Motamed et al. (2025), *Do generative video models understand physical principles?* (Physics-IQ)](https://arxiv.org/abs/2501.09038)
- [Hao et al. (2023), *Reasoning with Language Model is Planning with World Model* (RAP)](https://arxiv.org/abs/2305.14992)
