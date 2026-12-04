# Week 5: Planning with Learned Models: MuZero and TD-MPC

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Explain the value-equivalence idea and why MuZero does not reconstruct observations.
- Walk through MCTS with learned dynamics: selection, expansion and backup.
- Contrast tree search (discrete actions) with MPPI and CEM planning in TD-MPC (continuous actions).


## Scope and prerequisites

Weeks 3 and 4; tree search at the level of a first AI course.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Do we need to reconstruct pixels? Value equivalence |
| 25 min | MuZero: representation, dynamics and prediction functions with MCTS |
| 15 min | EfficientZero: sample-efficient MuZero |
| 25 min | TD-MPC and TD-MPC2: latent MPC with a learned value function |
| 10 min | Comparing Dreamer, MuZero and TD-MPC2 |


## Do we need to reconstruct pixels? Value equivalence

*To be written.*

## MuZero: representation, dynamics and prediction functions with MCTS

*To be written.*

## EfficientZero: sample-efficient MuZero

*To be written.*

## TD-MPC and TD-MPC2: latent MPC with a learned value function

*To be written.*

## Comparing Dreamer, MuZero and TD-MPC2

*To be written.*

## Key equation

MuZero unrolls its model for \(K\) steps and trains on

\[
    \mathcal{L} = \sum_{k=0}^{K}
      \ell^r(u_{t+k}, r^k_t) + \ell^v(z_{t+k}, v^k_t) + \ell^p(\pi_{t+k}, \mathbf{p}^k_t),
\]

with no reconstruction term.


## Code sketch

```bash
pip install mctx       # JAX MCTS with MuZero-style search
pip install LightZero  # MuZero / EfficientZero family implementations
```


## Open source tools

- [mctx](https://github.com/google-deepmind/mctx): JAX MCTS library with MuZero-style search.
- [LightZero](https://github.com/opendilab/LightZero): MuZero and EfficientZero family implementations ([arXiv:2310.08348](https://arxiv.org/abs/2310.08348)).
- [TD-MPC2](https://github.com/nicklashansen/tdmpc2): official code and checkpoints.


## Summary

*To be written.*


## Check your understanding

??? question "What is the main advantage of a value-equivalent model over a reconstructive one?"
    It spends capacity only on features relevant to reward, value and policy, rather than on every pixel.

??? question "Why does TD-MPC use a learned value function at the end of its planning horizon?"
    It lets a short planning horizon account for rewards beyond the horizon, keeping planning cheap while still being far-sighted.


## Further reading

- [Schrittwieser et al. (2019), *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model* (MuZero)](https://arxiv.org/abs/1911.08265)
- [Ye et al. (2021), *Mastering Atari Games with Limited Data* (EfficientZero)](https://arxiv.org/abs/2111.00210)
- [Hansen, Wang and Su (2022), *Temporal Difference Learning for Model Predictive Control* (TD-MPC)](https://arxiv.org/abs/2203.04955)
- [Hansen, Su and Wang (2023), *TD-MPC2: Scalable, Robust World Models for Continuous Control*](https://arxiv.org/abs/2310.16828)
