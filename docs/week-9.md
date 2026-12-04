# Week 9: Interactive Generated Environments: Playable World Models

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Explain how a latent action model infers controllable actions from action-free video.
- Describe the three components of Genie: video tokeniser, latent action model and dynamics model.
- Analyse why errors accumulate in autoregressive rollouts and how noise augmentation helps.


## Scope and prerequisites

Weeks 6 and 8.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 25 min | Genie: video tokeniser, latent action model and dynamics model |
| 20 min | Real-time neural game engines: GameNGen, DIAMOND CS:GO, Oasis |
| 20 min | Autoregressive drift, memory and noise augmentation |
| 15 min | Beyond open models: Genie 2 and Genie 3 |
| 10 min | Demos: Jafar on toy data; Open-Oasis (instructor demo) |


## Genie: video tokeniser, latent action model and dynamics model

*To be written.*

## Real-time neural game engines: GameNGen, DIAMOND CS:GO, Oasis

*To be written.*

## Autoregressive drift, memory and noise augmentation

*To be written.*

## Beyond open models: Genie 2 and Genie 3

*To be written.*

## Demos: Jafar on toy data; Open-Oasis (instructor demo)

*To be written.*

## Key equation

Genie's latent action model infers a discrete action from consecutive frames,

\[
    \tilde a_t = \operatorname{VQ}\!\left(e_\psi(\mathbf{x}_{1:t}, \mathbf{x}_{t+1})\right),
    \qquad \tilde a_t \in \{1, \dots, |A|\},
\]

trained so that a decoder can reconstruct \(\mathbf{x}_{t+1}\) from \(\mathbf{x}_{1:t}\) and \(\tilde a_t\).


## Code sketch

```bash
git clone https://github.com/FLAIROx/jafar     # JAX Genie reimplementation
git clone https://github.com/etched-ai/open-oasis  # playable Minecraft-style model
```


## Open source tools

- [Jafar](https://github.com/FLAIROx/jafar): open JAX reimplementation of Genie.
- [Open-Oasis](https://github.com/etched-ai/open-oasis): open inference code and 500M checkpoint for a playable Minecraft-style world model. **Instructor demo only** (needs a large GPU).
- [DIAMOND](https://github.com/eloialonso/diamond): CS:GO model (Week 6 repo).


## Summary

*To be written.*


## Check your understanding

??? question "How does Genie obtain actions from videos that have no action labels?"
    A latent action model infers a small discrete action between consecutive frames, trained so that the action helps predict the next frame.

??? question "Why does adding noise to past frames during training help long rollouts?"
    At test time the model conditions on its own imperfect outputs. Training on corrupted context teaches it to correct rather than amplify such errors.


## Further reading

- [Bruce et al. (2024), *Genie: Generative Interactive Environments*](https://arxiv.org/abs/2402.15391)
- [Valevski et al. (2024), *Diffusion Models Are Real-Time Game Engines* (GameNGen)](https://arxiv.org/abs/2408.14837)
- [Google DeepMind blog posts on Genie 2 (2024) and Genie 3 (2025)](https://deepmind.google/discover/blog/)
