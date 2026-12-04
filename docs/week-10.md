# Week 10: World Foundation Models for Physical AI

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Describe the pipeline of a world foundation model platform: curation, tokeniser, pretraining and post-training.
- Compare diffusion-based and autoregressive world foundation models.
- Plan a post-training experiment for a new robot or camera setup.


## Scope and prerequisites

Weeks 6 to 9.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | What is a world foundation model? |
| 20 min | Data curation and video tokenisers |
| 25 min | Diffusion versus autoregressive world foundation models |
| 20 min | Post-training for an embodiment; guardrails |
| 10 min | Instructor demo: a Cosmos-Predict rollout; V-JEPA 2-AC as the representation-space counterpoint |


## What is a world foundation model?

*To be written.*

## Data curation and video tokenisers

*To be written.*

## Diffusion versus autoregressive world foundation models

*To be written.*

## Post-training for an embodiment; guardrails

*To be written.*

## Instructor demo: a Cosmos-Predict rollout; V-JEPA 2-AC as the representation-space counterpoint

*To be written.*

## Key equation

Post-training adapts a pretrained model \(p_{\theta_0}\) to embodiment data
\(\mathcal{D}_{\text{robot}}\) by minimising the same generative loss from that starting point:

\[
    \theta^\star = \arg\min_\theta \;
    \mathbb{E}_{(\mathbf{x}, \mathbf{a}) \sim \mathcal{D}_{\text{robot}}}
    \left[\mathcal{L}_{\text{gen}}(\theta; \mathbf{x}, \mathbf{a})\right],
    \qquad \theta \leftarrow \theta_0 \text{ at initialisation}.
\]


## Code sketch

```bash
git clone https://github.com/nvidia-cosmos/cosmos-predict2.5
# Checkpoints are on Hugging Face; a large GPU is required
```


## Open source tools

- [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5): code and Hugging Face checkpoints. **Instructor demo only** (needs a large GPU).


## Summary

*To be written.*


## Check your understanding

??? question "Why pretrain on general video before post-training on robot data?"
    General video teaches broad visual and physical regularities from abundant data, so far less scarce robot data is needed to specialise the model.

??? question "Name one trade-off between diffusion and autoregressive world foundation models."
    Diffusion models tend to give higher visual quality but need many denoising steps; autoregressive models stream frames token by token but may accumulate errors.


## Further reading

- [NVIDIA (2025), *Cosmos World Foundation Model Platform for Physical AI*](https://arxiv.org/abs/2501.03575)
- [NVIDIA (2025), *World Simulation with Video Foundation Models for Physical AI* (Cosmos-Predict2.5)](https://arxiv.org/abs/2511.00062)
