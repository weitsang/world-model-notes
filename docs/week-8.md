# Week 8: Video Generation as World Simulation

!!! warning "Draft skeleton"
    This page is a scaffold. The section headings, outline, tools and readings are in place;
    the explanatory text, worked examples and figures are still to be written.

## Learning objectives

By the end of this week, you should be able to:

- Explain how conditioning a video model on actions or language turns it into a simulator.
- Describe the plan-as-video, then inverse-dynamics recipe.
- Identify failure modes: hallucinated objects, long-horizon inconsistency and physics violations.


## Scope and prerequisites

Week 6 diffusion.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | From video models to simulators: action and language conditioning |
| 20 min | UniSim: a learned interactive real-world simulator |
| 20 min | UniPi: plan as video, then inverse dynamics |
| 15 min | Navigation World Models |
| 15 min | Failure modes and demo with an open video diffusion model |


## From video models to simulators: action and language conditioning

*To be written.*

## UniSim: a learned interactive real-world simulator

*To be written.*

## UniPi: plan as video, then inverse dynamics

*To be written.*

## Navigation World Models

*To be written.*

## Failure modes and demo with an open video diffusion model

*To be written.*

## Key equation

An action-conditioned video world model samples future frames from

\[
    p_\theta(\mathbf{x}_{t+1:t+H} \mid \mathbf{x}_{1:t}, \mathbf{a}_{t:t+H-1}),
\]

and an inverse dynamics model recovers actions from a generated plan:
\(\hat{\mathbf{a}}_t = g_\psi(\mathbf{x}_t, \mathbf{x}_{t+1})\).


## Code sketch

```bash
pip install diffusers transformers accelerate
# See the Diffusers docs for open video generation pipelines
```


## Open source tools

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers): video pipelines for open video diffusion models.
- [NVIDIA Cosmos](https://github.com/nvidia-cosmos): Week 10 models (instructor demo only).


## Summary

*To be written.*


## Check your understanding

??? question "What makes a video generator a world model rather than only a video model?"
    It must respond correctly to actions or interventions, so that its predictions can be used for decision making, not just look plausible.

??? question "In the UniPi recipe, what does the inverse dynamics model do?"
    It infers the action that moves the scene from one generated frame to the next, turning a generated video plan into executable actions.


## Further reading

- [Yang et al. (2023), *Learning Interactive Real-World Simulators* (UniSim)](https://arxiv.org/abs/2310.06114)
- [Du et al. (2023), *Learning Universal Policies via Text-Guided Video Generation* (UniPi)](https://arxiv.org/abs/2302.00111)
- [Bar et al. (2024), *Navigation World Models*](https://arxiv.org/abs/2412.03572)
- [Brooks et al. (2024), *Video Generation Models as World Simulators* (OpenAI technical report)](https://openai.com/index/video-generation-models-as-world-simulators/)
