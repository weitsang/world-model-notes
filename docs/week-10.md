# Week 10: World Foundation Models for Physical AI

## Learning objectives

By the end of this week, you should be able to:

- Describe the pipeline of a world foundation model platform: curation, tokeniser, pretraining and post-training.
- Compare diffusion-based and autoregressive world foundation models.
- Plan a post-training experiment for a new robot or camera setup.


## Scope and prerequisites

Weeks 6 to 9. This week uses NVIDIA's **Cosmos** platform as the main case study because its paper
documents the whole pipeline and its code and weights are openly released. The models need large
GPUs, so running them is an instructor demo.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | What is a world foundation model? |
| 20 min | Data curation and video tokenisers |
| 25 min | Diffusion versus autoregressive world foundation models |
| 20 min | Post-training for an embodiment; guardrails |
| 10 min | Instructor demo: a Cosmos-Predict rollout; V-JEPA 2-AC as the representation-space counterpoint |


## What is a world foundation model?

In language, a **foundation model** is pretrained once on a broad corpus and then adapted
(fine-tuned, prompted) for many downstream uses. A **world foundation model** (WFM) applies the same
recipe to physical dynamics: pretrain a large video world model on a huge, diverse video corpus, then
**post-train** it into specialised world models for particular robots, vehicles or cameras.

Why would this help **physical AI**, meaning robots and autonomous vehicles?

- **Data scarcity.** Action-labelled data for any one robot is expensive. General video of the
  physical world is abundant. Pretraining learns general visual dynamics (objects, lighting,
  occlusion, motion) that every embodiment shares.
- **Safe, cheap testing.** A world model can generate scenarios (rare events, edge cases) for
  training and evaluating policies, without real-world risk.
- **Synthetic data.** Generated video can augment real datasets, for example by changing weather or
  lighting while keeping the scene layout.

The NVIDIA *Cosmos World Foundation Model Platform for Physical AI* (2025) frames a WFM platform as
four parts, plus safety:

```text
  raw video ──► 1. curation ──► clips + captions ──► 2. tokenizer ──► latents/tokens
                                                                         │
                                                       3. pretrain WFM (diffusion or autoregressive)
                                                                         │
                         4. post-train on embodiment data (camera poses, robot actions, driving)
                                                                         │
                                              guardrails on inputs and outputs
```

Compare this with the agent world models of Weeks 3–5, trained from scratch for one task with a few
hours of data. A WFM inverts that: enormous generic pretraining, then a small amount of
task-specific data.


## Data curation and video tokenisers

### Curation

For a WFM, data **quality and diversity** matter as much as quantity. Cosmos started from about 20
million hours of raw video, at resolutions from 720p to 4K, and produced about 100 million clips
(2 to 60 seconds) for pretraining and about 10 million for fine-tuning. The curation pipeline has
stages that are worth knowing because every large video model needs some version of them:

1. **Splitting** long videos into shots at scene cuts, so a clip does not jump between unrelated
   scenes. A world model trained on cuts would learn that the world can teleport.
2. **Filtering** for quality and relevance: remove clips with little motion, heavy overlays or text,
   poor visual quality, or content irrelevant to physical AI. Classifiers prioritise categories such
   as driving, human motion, hand and object manipulation, and nature dynamics.
3. **Captioning** each clip with a vision-language model, so the model can be conditioned on text.
4. **Deduplication**, so that common content does not dominate.
5. **Sharding** by resolution, length and content for efficient training.

### Video tokenisers

Raw video is far too large to model directly: a 5-second 720p clip at 24 fps is about 330 million
numbers. A video tokenizer compresses it in **time and space**.

| | Continuous tokenizer | Discrete tokenizer |
| --- | --- | --- |
| Output | Real-valued latent vectors | Integer token indices |
| Used by | Diffusion WFMs | Autoregressive WFMs |
| Quantiser | None (an autoencoder) | Finite Scalar Quantization (FSQ) |
| Cosmos variants | CV4×8×8, CV8×8×8, CV8×16×16 | DV4×8×8, DV8×8×8, DV8×16×16 |

The names give compression factors as time × height × width: CV8×16×16 reduces 8 frames to 1 latent
frame and each \(16 \times 16\) pixel patch to one latent vector. The tokenizers are **causal** in
time: a latent frame depends only on current and past input frames. That lets the same tokenizer
encode a single image (the first frame) and makes it compatible with autoregressive prediction.

**Finite scalar quantisation** (FSQ) replaces the learned VQ-VAE codebook of Week 6 with a fixed
grid: each of a few latent dimensions is bounded and rounded to one of a small number of levels.
Cosmos's discrete tokenizer uses 6 dimensions with levels (8, 8, 8, 5, 5, 5), giving
\(8^3 \times 5^3 = 64{,}000\) possible tokens. There is no codebook to collapse.

!!! tip "The compression trade-off"
    Higher compression makes generation cheaper and lets the model see longer clips, but loses
    detail, the same tension we saw between IRIS and DIAMOND in Week 6.


## Diffusion versus autoregressive world foundation models

Cosmos trains both families on the same data and tokenizers, which makes a useful comparison.

### Diffusion WFMs

The diffusion models (Cosmos-Predict1 7B and 14B) are **latent diffusion Transformers** operating on
continuous tokens. Variants include:

- **Text2World**: generate a video from a text prompt.
- **Video2World**: continue a given video (or image), optionally guided by text. This is the form
  that acts as a world model: given the past, predict the future.

The whole clip's latents are denoised **jointly**, so every frame is refined together, which gives
high visual quality and temporal coherence within the clip. Longer videos are produced by
conditioning a new clip on the end of the previous one.

The later **Cosmos-Predict2.5** (2025) unifies Text2World, Image2World and Video2World in a single
**flow-based** model (flow matching is a close relative of diffusion that learns a velocity field
transporting noise to data), uses the Cosmos-Reason1 vision-language model for text grounding, is
trained on about 200 million curated clips, is refined with reinforcement learning-based
post-training, and is released at 2B and 14B parameters.

### Autoregressive WFMs

The autoregressive models (4B and 12B base) are **GPT-style Transformers** that predict the next
discrete video token given all previous ones, exactly as IRIS (Week 6) did at much smaller scale.
Because heavy discrete compression causes visible artefacts, Cosmos adds a **diffusion decoder** that
maps the discrete tokens to higher-quality continuous tokens before decoding to pixels.

### Comparison

| | Diffusion WFM | Autoregressive WFM |
| --- | --- | --- |
| Tokens | Continuous | Discrete |
| Generation | Iterative denoising of a whole clip | Token by token, frame by frame |
| Strengths | Visual quality; coherent within a clip | Natural streaming; reuses LLM infrastructure (KV caching, scaling know-how); easy to condition on any prefix |
| Weaknesses | Many denoising steps; extending beyond a clip needs chaining | Compression artefacts; error accumulation token by token |
| Interaction | Clip-level (or chunked) | Naturally frame-by-frame |

There is no settled winner. Week 9's playable models illustrate a middle ground: generate frame by
frame autoregressively, but use diffusion within each frame.


## Post-training for an embodiment; guardrails

### Post-training

A pretrained WFM knows general visual dynamics but not **your** robot's action space, camera
placement or task. **Post-training** fine-tunes it on a smaller dataset from the target setting,
starting from the pretrained weights:

\[
    \theta^\star = \arg\min_\theta \;
    \mathbb{E}_{(\mathbf{x}, \mathbf{a}) \sim \mathcal{D}_{\text{robot}}}
    \left[\mathcal{L}_{\text{gen}}(\theta; \mathbf{x}, \mathbf{a})\right],
    \qquad \theta \leftarrow \theta_0 .
\]

The Cosmos paper demonstrates three kinds:

1. **Camera control**: add camera pose as a conditioning input, so the generated world can be
   navigated; the result behaves like a 3D-consistent explorable scene.
2. **Robotic manipulation**: condition on language instructions or on robot actions, fine-tuned on
   video-action sequences, producing an action-conditioned world model of a manipulator.
3. **Autonomous driving**: generate multi-view driving video consistent across several car cameras,
   optionally following a specified trajectory.

New conditioning signals (actions, camera poses) need **new input layers**, typically small embedding
networks whose outputs are added to the timestep embedding or injected through cross-attention, which
are trained from scratch while the rest of the network is fine-tuned.

!!! example "Planning a post-training experiment"
    Suppose you want a world model of a new mobile robot with a single front camera and
    (linear, angular) velocity commands.

    1. **Data.** Collect teleoperated driving with synchronised video and velocity commands, covering
       the environments and behaviours you care about, including failures (bumping, getting stuck).
    2. **Conditioning.** Start from a Video2World checkpoint. Add an action embedding for the
       velocity command at each latent frame. Note the tokenizer's temporal compression: one latent
       frame covers several video frames, so actions must be aggregated to match.
    3. **Training.** Fine-tune with the same generative loss; hold out whole trajectories (not random
       frames) for validation.
    4. **Evaluation.** Check visual quality (FVD), **action following** (does the camera motion in the
       generated video match the commanded velocities? estimate it with visual odometry), and
       downstream usefulness (does a policy evaluated in the model rank the same as in the real
       world?).

### Guardrails

A model that can generate realistic video of people and places can be misused. Cosmos includes a
**pre-guard** that blocks harmful text prompts and a **post-guard** that screens generated video
(including face blurring). For physical AI there is a second, distinct safety question: whether a
policy trained or verified in a world model is safe in reality. That is a topic of Week 11.


## Instructor demo: a Cosmos-Predict rollout; V-JEPA 2-AC as the representation-space counterpoint

The demo runs a **Video2World** rollout with Cosmos-Predict2.5 from a short robot or driving clip,
and then compares it with Week 7's V-JEPA 2-AC.

| | Cosmos-Predict (generative WFM) | V-JEPA 2-AC (representation-space world model) |
| --- | --- | --- |
| Predicts | Pixels (via latents) | Embeddings |
| Can render the future for humans | Yes | No |
| Pretraining objective | Generate video | Predict masked video embeddings |
| Planning | Possible but expensive (generate, then score) | Designed for it: CEM in embedding space |
| Typical uses | Synthetic data, scenario generation, policy evaluation | Zero-shot goal-reaching, perception features |

Questions to discuss during the demo: Does the generated continuation respect object permanence and
contact? How quickly does it drift? What would you need to measure to trust it for evaluating a robot
policy?


## Key equation

Post-training adapts a pretrained model \(p_{\theta_0}\) to embodiment data
\(\mathcal{D}_{\text{robot}}\) by minimising the same generative loss from that starting point:

\[
    \theta^\star = \arg\min_\theta \;
    \mathbb{E}_{(\mathbf{x}, \mathbf{a}) \sim \mathcal{D}_{\text{robot}}}
    \left[\mathcal{L}_{\text{gen}}(\theta; \mathbf{x}, \mathbf{a})\right],
    \qquad \theta \leftarrow \theta_0 \text{ at initialisation}.
\]

The number of distinct FSQ tokens is the product of the levels per dimension:

\[
    |\mathcal{V}| = \prod_{i=1}^{d} L_i, \qquad \text{e.g. } 8 \cdot 8 \cdot 8 \cdot 5 \cdot 5 \cdot 5 = 64{,}000 .
\]


## Code sketch

```bash
git clone https://github.com/nvidia-cosmos/cosmos-predict2.5
# Checkpoints are on Hugging Face; a large GPU is required
```

Finite scalar quantisation, the discrete bottleneck used by the Cosmos discrete tokenizer:

```python
import torch

def fsq(z, levels=(8, 8, 8, 5, 5, 5)):
    L = torch.tensor(levels, dtype=z.dtype)
    half = (L - 1) / 2
    offset = (L % 2 == 0) * 0.5                 # even level counts need a half-step offset
    bounded = torch.tanh(z) * half - offset     # squash each dimension into its range
    q = torch.round(bounded)
    return bounded + (q - bounded).detach()     # straight-through, as in VQ-VAE
```


## Open source tools

- [Cosmos-Predict2.5](https://github.com/nvidia-cosmos/cosmos-predict2.5): code and Hugging Face checkpoints. **Instructor demo only** (needs a large GPU).
- [Cosmos-Predict1](https://github.com/nvidia-cosmos/cosmos-predict1): the first-generation diffusion and autoregressive WFMs and tokenizers described in the 2025 platform paper.


## Summary

- A world foundation model is pretrained on huge, diverse video and post-trained into specialised
  world models for particular embodiments, addressing the scarcity of action-labelled robot data.
- Curation (shot splitting, filtering, captioning, deduplication) turned about 20 million hours of
  raw video into about 100 million training clips for Cosmos.
- Causal video tokenizers compress time and space; continuous tokens feed diffusion WFMs and
  FSQ-based discrete tokens feed autoregressive WFMs.
- Diffusion WFMs give high-quality clips by joint denoising; autoregressive WFMs stream token by
  token and reuse LLM tooling but suffer compression artefacts, which Cosmos mitigates with a
  diffusion decoder.
- Post-training adds conditioning for camera pose, robot actions or driving trajectories; guardrails
  screen inputs and outputs.
- Generative WFMs and representation-space models like V-JEPA 2-AC make different trade-offs between
  rendering and efficient planning.


## Check your understanding

??? question "Why do world foundation models pretrain on general video rather than only on robot data?"
    Robot data with actions is scarce and expensive. General video is abundant and teaches shared visual dynamics, so far less robot data is needed in post-training.

??? question "Why must actions be aggregated when post-training with a tokenizer that compresses time by 8?"
    One latent frame summarises 8 video frames, so the conditioning must describe the actions taken over that whole window.

??? question "Why does Cosmos's autoregressive model use a diffusion decoder?"
    Heavily compressed discrete tokens lose detail. A diffusion decoder maps them to richer continuous latents before pixel decoding, reducing artefacts.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** What best describes a world foundation model?

- A. A small model trained from scratch for one robot task
- B. A physics engine with hand-written rules
- C. A large video world model pretrained on broad data and then post-trained into specialised world models
- D. A reward model for RL

??? success "Answer"
    **C.** The defining pattern is broad pretraining followed by adaptation, as with language
    foundation models.

**Q2.** Why does the curation pipeline split long videos at scene cuts?

- A. A model trained on clips spanning cuts would learn that the world can jump discontinuously between unrelated scenes
- B. Short clips have higher resolution
- C. Captioning models cannot read long videos
- D. It removes the need for a tokenizer

??? success "Answer"
    **A.** Cuts are editing artefacts, not physics. A world model should learn continuous dynamics.

**Q3.** A Cosmos tokenizer is labelled CV8×16×16. What does this mean?

- A. 8 latent channels and a 16 × 16 output image
- B. A discrete tokenizer with 8 × 16 × 16 codebook entries
- C. 8 video frames and 16 × 16 pixel patches are each compressed by these factors in time, height and width, with continuous latents
- D. The model has 8 layers and 16 heads

??? success "Answer"
    **C.** CV denotes a continuous tokenizer; the factors are temporal × spatial compression.

**Q4.** Why are the Cosmos tokenizers designed to be causal in time?

- A. So that a latent frame depends only on current and past frames, allowing images and autoregressive prediction to use the same tokenizer
- B. To make training non-deterministic
- C. To increase the compression ratio
- D. Because diffusion models require future frames

??? success "Answer"
    **A.** Causality means the first frame can be encoded on its own (an image) and the future never
    leaks into the encoding of the past.

**Q5.** How does finite scalar quantisation (FSQ) differ from VQ-VAE quantisation?

- A. FSQ uses a larger learned codebook
- B. FSQ rounds each of a few bounded latent dimensions to a fixed set of levels, so there is no learned codebook to collapse
- C. FSQ does not produce discrete tokens
- D. FSQ needs no straight-through estimator because rounding is differentiable

??? success "Answer"
    **B.** The implicit codebook is the grid of level combinations. Rounding still needs a
    straight-through estimator (D).

**Q6.** With FSQ levels (8, 8, 8, 5, 5, 5), how many distinct tokens are possible?

- A. 39
- B. 6
- C. 512
- D. 64,000

??? success "Answer"
    **D.** \(8^3 \times 5^3 = 512 \times 125 = 64{,}000\). 39 (A) is the sum of the levels.

**Q7.** Which is a typical advantage of an autoregressive WFM over a diffusion WFM?

- A. It produces higher visual quality from heavy compression
- B. It needs no tokenizer
- C. It streams naturally token by token and frame by frame, and reuses LLM infrastructure such as KV caching
- D. It never accumulates errors

??? success "Answer"
    **C.** Autoregressive generation fits streaming and interactive use. It suffers compression
    artefacts (A) and accumulates errors (D).

**Q8.** You post-train a Video2World model for a robot with velocity commands. What new component is usually needed?

- A. A new tokenizer trained from scratch on the robot data
- B. An action-embedding input layer, trained from scratch, that injects the commands into the network
- C. A reward model
- D. A language model to replace the denoiser

??? success "Answer"
    **B.** The pretrained network has no input for actions. A small embedding module is added, while
    the rest is fine-tuned from the pretrained weights.

**Q9.** Which evaluation would best test whether your post-trained robot world model is actually useful for control, beyond looking realistic?

- A. Only computing FVD on held-out clips
- B. Counting the number of parameters
- C. Measuring caption quality
- D. Checking that generated camera motion follows commanded actions and that policies rank the same in the model as in the real world

??? success "Answer"
    **D.** Realism (A) is necessary but not sufficient; a world model must respond correctly to
    actions and support decisions.

**Q10.** Compared with Cosmos-Predict, what is a key trade-off of V-JEPA 2-AC as a world model?

- A. It cannot plan at all
- B. It plans efficiently in embedding space but cannot render its predicted futures as video for humans
- C. It requires 20 million hours of robot data
- D. It is a physics engine

??? success "Answer"
    **B.** Predicting embeddings makes planning cheap and ignores irrelevant detail, at the cost of not
    producing images. V-JEPA 2-AC used under 62 hours of robot video (C).


## Further reading

- [NVIDIA (2025), *Cosmos World Foundation Model Platform for Physical AI*](https://arxiv.org/abs/2501.03575)
- [NVIDIA (2025), *World Simulation with Video Foundation Models for Physical AI* (Cosmos-Predict2.5)](https://arxiv.org/abs/2511.00062)
