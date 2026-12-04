# Week 7: Predicting in Representation Space: JEPA

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Contrast generative (pixel) prediction with joint-embedding prediction.
- Explain representation collapse and the stop-gradient and EMA remedy.
- Describe how a frozen encoder plus a learned latent predictor supports zero-shot planning.


## Scope and prerequisites

Weeks 2 and 6.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Why predict pixels at all? Generative versus joint-embedding prediction |
| 20 min | Collapse and how to avoid it: EMA targets and stop-gradients |
| 20 min | I-JEPA and V-JEPA: masked prediction in embedding space |
| 25 min | Planning on frozen features: V-JEPA 2-AC and DINO-WM |
| 10 min | Worked example: probing pretrained V-JEPA 2 features |


## Why predict pixels at all? Generative versus joint-embedding prediction

*To be written.*

## Collapse and how to avoid it: EMA targets and stop-gradients

*To be written.*

## I-JEPA and V-JEPA: masked prediction in embedding space

*To be written.*

## Planning on frozen features: V-JEPA 2-AC and DINO-WM

*To be written.*

## Worked example: probing pretrained V-JEPA 2 features

*To be written.*

## Key equation

A JEPA predicts the target embedding from the context embedding:

\[
    \mathcal{L} = \left\| g_\phi\!\left(f_\theta(\mathbf{x}_{\text{context}}), \mathbf{m}\right)
      - \operatorname{sg}\!\left[\bar f(\mathbf{x}_{\text{target}})\right] \right\|_1,
\]

where \(\bar f\) is an exponential moving average of \(f_\theta\) and \(\operatorname{sg}\) stops gradients.


## Code sketch

```python
import torch

# Load a pretrained V-JEPA 2 encoder via torch.hub (see the repo README for model names)
encoder = torch.hub.load("facebookresearch/vjepa2", "vjepa2_vit_large")
```


## Open source tools

- [V-JEPA 2](https://github.com/facebookresearch/vjepa2): official code; checkpoints also on Hugging Face `transformers`.
- [DINO-WM](https://github.com/gaoyuezhou/dino_wm): official code.


## Summary

*To be written.*


## Check your understanding

??? question "What is representation collapse, and why is it a risk in JEPA training?"
    The encoder could map every input to the same vector, making prediction trivially perfect. EMA targets and stop-gradients prevent this.

??? question "Why might predicting in representation space be easier than predicting pixels?"
    Many pixel details (leaf textures, sensor noise) are unpredictable and irrelevant; an embedding can discard them and keep what is predictable.


## Further reading

- [Assran et al. (2023), *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA)](https://arxiv.org/abs/2301.08243)
- [Bardes et al. (2024), *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA)](https://arxiv.org/abs/2404.08471)
- [Assran et al. (2025), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985)
- [Zhou et al. (2024), *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*](https://arxiv.org/abs/2411.04983)
