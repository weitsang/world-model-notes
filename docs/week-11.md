# Week 11: World Models in Robotics and Autonomous Driving

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Explain how Dreamer-style world models enable real-robot learning with little data.
- Describe how driving world models are conditioned on actions, text and trajectories.
- Discuss evaluation and safety for world-model-based training of real systems.


## Scope and prerequisites

Weeks 4, 5 and 8.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | The cost of real-world data and the sim-to-real gap |
| 20 min | DayDreamer: Dreamer on physical robots |
| 25 min | Driving world models: GAIA-1 and Vista |
| 15 min | Evaluation and safety in safety-critical settings |
| 15 min | Worked example: robot datasets and policies with LeRobot |


## The cost of real-world data and the sim-to-real gap

*To be written.*

## DayDreamer: Dreamer on physical robots

*To be written.*

## Driving world models: GAIA-1 and Vista

*To be written.*

## Evaluation and safety in safety-critical settings

*To be written.*

## Worked example: robot datasets and policies with LeRobot

*To be written.*

## Key equation

A policy \(\pi\) evaluated in a learned simulator estimates

\[
    \hat J(\pi) = \mathbb{E}_{p_\theta,\, \pi}\!\left[\sum_{t=0}^{H} \gamma^t r_t\right],
\]

whose error grows with the model's deviation from the true dynamics.


## Code sketch

```bash
pip install lerobot
# Browse open robot datasets: https://huggingface.co/lerobot
```


## Open source tools

- [LeRobot](https://github.com/huggingface/lerobot): robot datasets, simulators and policies.
- [TD-MPC2 and DreamerV3](https://github.com/nicklashansen/tdmpc2): reuse Weeks 4 and 5 on simulated robot tasks.


## Summary

*To be written.*


## Check your understanding

??? question "Why is a learned simulator useful for evaluating a driving policy?"
    It can generate rare and dangerous scenarios safely and cheaply, which are hard to collect on real roads.

??? question "What is one risk of trusting a policy that scores well inside a learned simulator?"
    The policy may exploit model errors that do not exist in reality, so its real performance can be much worse.


## Further reading

- [Wu et al. (2022), *DayDreamer: World Models for Physical Robot Learning*](https://arxiv.org/abs/2206.14176)
- [Hu et al. (2023), *GAIA-1: A Generative World Model for Autonomous Driving*](https://arxiv.org/abs/2309.17080)
- [Gao et al. (2024), *Vista: A Generalizable Driving World Model with High Fidelity and Versatile Controllability*](https://arxiv.org/abs/2405.17398)
