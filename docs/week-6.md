# Week 6: The Generative Toolkit: Tokenizers, Transformers and Diffusion

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Explain vector quantisation, the codebook and the straight-through estimator in VQ-VAE.
- State the DDPM forward and reverse processes and the noise-prediction training objective.
- Explain how a tokenizer plus Transformer (IRIS) or a frame-level diffusion model (DIAMOND) forms a world model, and compare their sampling cost.


## Scope and prerequisites

Week 2 VAEs; Transformers are reviewed in lecture. No prior diffusion knowledge is assumed.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | Discrete tokenizers: VQ-VAE, codebooks and the straight-through estimator |
| 15 min | Autoregressive Transformers over tokens |
| 25 min | Denoising diffusion: forward noising, reverse denoising and the DDPM loss |
| 20 min | Worked examples as world models: IRIS and DIAMOND |
| 10 min | Bridge to later weeks: scaling these tools to video |


## Discrete tokenizers: VQ-VAE, codebooks and the straight-through estimator

*To be written.*

## Autoregressive Transformers over tokens

*To be written.*

## Denoising diffusion: forward noising, reverse denoising and the DDPM loss

*To be written.*

## Worked examples as world models: IRIS and DIAMOND

*To be written.*

## Bridge to later weeks: scaling these tools to video

*To be written.*

## Key equation

The simplified DDPM objective trains a network to predict the added noise:

\[
    \mathcal{L}(\theta) =
    \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}, t}
    \left\| \boldsymbol{\epsilon} -
      \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol{\epsilon},\, t\right)
    \right\|^2 .
\]


## Code sketch

```bash
git clone https://github.com/eloialonso/diamond
cd diamond
# Follow the README to play an Atari or CS:GO world model interactively
```


## Open source tools

- [IRIS](https://github.com/eloialonso/iris): official code.
- [DIAMOND](https://github.com/eloialonso/diamond): includes playable Atari and CS:GO world models.
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers): for the diffusion worked example.


## Summary

*To be written.*


## Check your understanding

??? question "Why does VQ-VAE need the straight-through estimator?"
    Choosing the nearest codebook vector is not differentiable. The estimator copies the decoder's gradient straight to the encoder output, skipping the quantisation step.

??? question "What is lost when frames are compressed into a small number of discrete tokens?"
    Small but important details, such as a distant enemy or a score digit, may be dropped, which can mislead an agent trained in imagination.


## Further reading

- [van den Oord, Vinyals and Kavukcuoglu (2017), *Neural Discrete Representation Learning* (VQ-VAE)](https://arxiv.org/abs/1711.00937)
- [Ho, Jain and Abbeel (2020), *Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239)
- [Micheli, Alonso and Fleuret (2022), *Transformers are Sample-Efficient World Models* (IRIS)](https://arxiv.org/abs/2209.00588)
- [Alonso et al. (2024), *Diffusion for World Modeling: Visual Details Matter in Atari* (DIAMOND)](https://arxiv.org/abs/2405.12399)
- [Optional: Robine et al. (2023), *Transformer-based World Models Are Happy With 100k Interactions* (TWM)](https://arxiv.org/abs/2303.07109)
