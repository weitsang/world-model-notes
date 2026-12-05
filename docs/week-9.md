# Week 9: Interactive Generated Environments: Playable World Models

## Learning objectives

By the end of this week, you should be able to:

- Explain how a latent action model infers controllable actions from action-free video.
- Describe the three components of Genie: video tokeniser, latent action model and dynamics model.
- Analyse why errors accumulate in autoregressive rollouts and how noise augmentation helps.


## Scope and prerequisites

Weeks 6 and 8: VQ-VAE, Transformers, diffusion, and action-conditioned video models.

So far, generative world models have mostly been tools for agents. This week the "user" of the world
model can be a **person**: a playable world model generates a game or 3D environment frame by frame
in response to keyboard and mouse input, with no game engine underneath.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 25 min | Genie: video tokeniser, latent action model and dynamics model |
| 20 min | Real-time neural game engines: GameNGen, DIAMOND CS:GO, Oasis |
| 20 min | Autoregressive drift, memory and noise augmentation |
| 15 min | Beyond open models: Genie 2 and Genie 3 |
| 10 min | Demos: Jafar on toy data; Open-Oasis (instructor demo) |


## Genie: video tokeniser, latent action model and dynamics model

Action-conditioned models need **action labels**: the controller input that produced each frame.
Internet video has none. There are millions of hours of people playing games, but no record of the
buttons they pressed. Bruce et al.'s **Genie** (2024) asks: can we learn a controllable world model
from video alone?

Genie is an 11-billion-parameter "foundation world model" trained on a large dataset of unlabelled
internet videos of 2D platformer games. After training, a user can give it a single image (a game
screenshot, a sketch, even a photo) and then **control** the generated world frame by frame with a
small set of discrete actions that the model discovered on its own. It has three components, all
built on a memory-efficient **spatiotemporal (ST) Transformer** that alternates attention within a
frame (spatial) and across time at each position (temporal, causally masked).

### 1. Video tokeniser

A VQ-VAE (Week 6) with ST-Transformer encoder and decoder compresses each frame into a grid of
discrete tokens. Because the encoder attends over time, each frame's tokens can use information from
previous frames, giving better video reconstruction than a per-frame tokenizer.

### 2. Latent action model (LAM)

This is the key idea. The LAM is trained to answer: "what *discrete* thing happened between frame
\(t\) and frame \(t+1\)?"

```text
 x_1 ... x_t, x_{t+1}  ──► LAM encoder ──► continuous ──► VQ (|A| = 8 codes) ──► ã_t
                                                                                    │
 x_1 ... x_t  ─────────────────────────────────────────────► LAM decoder ◄─────────┘
                                                                  │
                                                         reconstruct x_{t+1}
```

- The encoder sees the past frames **and** the next frame, and outputs a continuous vector, which is
  quantised to one of a very small number of codes (8 in Genie).
- The decoder sees only the past frames and the latent action code, and must reconstruct the next
  frame.

The **bottleneck** forces meaning onto the codes. The decoder cannot see \(x_{t+1}\), so the only way
to reconstruct it is to receive, through just 3 bits, the most useful information about what changed.
In platformer videos the most consistent source of change is the player's control: move left, move
right, jump. So the codes come to mean something like actions, and they are **consistent across
games and contexts**: the same code makes the character jump in different worlds.

The LAM is an inverse dynamics model (Week 8) learned **without labels**. After training, only its
codebook is kept; at play time the user chooses the code.

### 3. Dynamics model

A MaskGIT-style ST-Transformer takes the past frame tokens and latent actions and predicts the next
frame's tokens. MaskGIT predicts many masked tokens in parallel and refines them over a few
iterations, rather than generating one token at a time as in IRIS (Week 6), which makes generation
faster.

At play time: tokenise the prompt image, let the user choose a latent action, predict the next frame
tokens, decode, repeat.

!!! tip "Why latent actions matter beyond games"
    The paper also trained a smaller Genie on robot videos without actions and showed that latent
    actions learned from video can be used to imitate behaviours from unseen videos. Latent action
    models are now a common way to pretrain robot policies on human and internet video that lacks
    action labels.


## Real-time neural game engines: GameNGen, DIAMOND CS:GO, Oasis

A second line of work trains a world model on a **single game**, with action labels, and aims for
real-time play that is hard to tell apart from the real game.

### GameNGen

Valevski et al.'s **GameNGen** (2024) simulates the classic game DOOM at 20 frames per second on a
single TPU. Training has two phases:

1. An RL agent learns to play DOOM, and its gameplay (frames and actions) is recorded. Using an agent
   rather than random play produces diverse, realistic trajectories.
2. A diffusion model, fine-tuned from a pretrained image diffusion model, is trained to predict the
   next frame given a window of past frames and actions.

Next-frame prediction reaches a PSNR of 29.4, comparable to lossy JPEG compression, and human raters
were only slightly better than chance at telling short clips of the real game from simulated ones,
even after minutes of autoregressive play. Real-time speed comes from using very few denoising steps
per frame.

### DIAMOND CS:GO

The DIAMOND authors (Week 6) trained their pixel-space diffusion world model on recorded human
*Counter-Strike: Global Offensive* gameplay. The code repository includes the trained model, which
can be played interactively on a consumer GPU. It shows the strengths (recognisable maps, weapon
animations) and weaknesses (drift when looking away and back) of a model trained on a limited
static dataset.

### Oasis

**Oasis**, from Decart and Etched (2024), is a playable world model of a Minecraft-style open world.
The open release, **Open-Oasis 500M**, is a diffusion Transformer (DiT) operating in the latent space
of a ViT-based VAE, generating frames autoregressively conditioned on the user's keyboard and mouse
input. Its open code and checkpoint make it a useful case study, but it needs a large GPU, so in this
course it is an instructor demo.

| | Genie | GameNGen | DIAMOND CS:GO | Open-Oasis |
| --- | --- | --- | --- | --- |
| Training data | Unlabelled internet platformer video | RL agent play of one game | Human play of one game | Minecraft-style gameplay |
| Action labels | No (latent actions) | Yes | Yes | Yes |
| Generator | MaskGIT Transformer over tokens | Diffusion (pixel/latent image model) | Pixel-space diffusion | Latent diffusion Transformer |
| Generalises to new worlds? | Yes, from a prompt image | No, one game | No, one game | Limited to its training world |
| Open code | Reimplementation (Jafar) | No | Yes | Yes (500M) |


## Autoregressive drift, memory and noise augmentation

A playable model generates frame \(t+1\) from its **own** previous outputs. During training, however,
the context frames are **real** frames from the dataset. This mismatch is called **exposure bias**.

```text
 training:   real x_{t-k..t}       ──► model ──► x̂_{t+1}   (compare with real x_{t+1})
 play:       generated x̂_{t-k..t}  ──► model ──► x̂_{t+1}   (inputs already contain errors)
```

Small artefacts in generated frames (a slightly blurred edge, a colour shift) are inputs the model
never saw during training. It may amplify them, and after tens or hundreds of steps the image
degrades into noise. This is the generative version of the **compounding error** from Week 1.

### Noise augmentation

GameNGen's remedy, also used in DIAMOND and many later models, is simple: during training, **add
random Gaussian noise to the context frames** and tell the model the noise level as an extra input.

- The model learns that its context may be corrupted and that it should **correct** rather than copy
  errors.
- At play time, a small amount of noise can be added to the generated context, which matches the
  training conditions.

GameNGen reported that without noise augmentation quality degrades rapidly over the rollout, while
with it the quality stays stable. A related idea, **diffusion forcing**, trains with an independent
noise level for each frame in the sequence, so that the model can treat past frames as "partially
noisy" at inference.

### Memory

A playable model only sees a **finite context window** of past frames (or latents). Anything that
left the window is forgotten. If you walk away from a house and come back after the window has
passed, the model will generate a new, plausible house rather than the same one. Remedies being
explored include longer context with efficient attention, compressed memory tokens, and explicit
3D or map-like memory. This is one of the central open problems revisited in Week 12.


## Beyond open models: Genie 2 and Genie 3

Google DeepMind has described two larger successors in blog posts (no full papers).

**Genie 2** (December 2024) generates playable **3D** worlds from a single prompt image. It is an
autoregressive latent diffusion model: an autoencoder compresses frames into latents, and a
Transformer dynamics model with a causal mask predicts the next latent from past latents and the
current keyboard and mouse action, with classifier-free guidance to strengthen action control. The
blog reports object interactions, physics effects such as water and smoke, and memory of parts of the
world that go off-screen, with consistency for up to about a minute. DeepMind's SIMA agent was
evaluated following language instructions inside Genie 2 worlds.

**Genie 3** (August 2025) runs **in real time** at 720p and 24 frames per second, with environments
remaining largely consistent for several minutes and visual memory reaching back about one minute.
It adds **promptable world events**: text instructions that change the world during play (new objects,
different weather), which enable counterfactual "what if" scenarios. The blog lists limitations,
including a limited action space for agents, difficulty modelling multiple interacting agents, and
interaction lasting minutes rather than hours. It is available only as a limited research preview.

!!! note "Claims from blog posts"
    These results are described in company blog posts and demos, not peer-reviewed papers with open
    code or models. Treat them as evidence of what is possible, not as reproducible results.


## Demos: Jafar on toy data; Open-Oasis (instructor demo)

- **Jafar** is an open JAX reimplementation of Genie, small enough to train on the CoinRun procedural
  platformer. It trains the three components separately: tokenizer first, then the latent action
  model, then the dynamics model using both. Inspecting the learned latent actions (decode the same
  frame with each of the action codes) shows whether they have taken on consistent meanings.
- **Open-Oasis** (instructor demo): generate a short interactive rollout from a prompt frame and an
  action sequence, and watch for drift and memory loss when the camera turns away and back.


## Key equation

Genie's latent action model infers a discrete action from consecutive frames,

\[
    \tilde a_t = \operatorname{VQ}\!\left(e_\psi(\mathbf{x}_{1:t}, \mathbf{x}_{t+1})\right),
    \qquad \tilde a_t \in \{1, \dots, |A|\},
\]

trained so that a decoder can reconstruct \(\mathbf{x}_{t+1}\) from \(\mathbf{x}_{1:t}\) and \(\tilde a_t\).

Noise augmentation trains the next-frame model on corrupted context:

\[
    \tilde{\mathbf{x}}_{t-k:t} = \mathbf{x}_{t-k:t} + \sigma\,\boldsymbol{\epsilon}, \qquad
    \sigma \sim p(\sigma), \qquad
    \text{model input} = (\tilde{\mathbf{x}}_{t-k:t}, \sigma, \mathbf{a}_{t-k:t}).
\]


## Code sketch

```bash
git clone https://github.com/FLAIROx/jafar     # JAX Genie reimplementation
git clone https://github.com/etched-ai/open-oasis  # playable Minecraft-style model
```

Noise augmentation of the context, in outline:

```python
def training_step(frames, actions, model):          # frames: (B, k+1, C, H, W)
    context, target = frames[:, :-1], frames[:, -1]
    sigma = torch.rand(context.shape[0]) * max_sigma                # random corruption level
    noisy_context = context + sigma.view(-1, 1, 1, 1, 1) * torch.randn_like(context)
    return model.diffusion_loss(target, cond=(noisy_context, sigma, actions))
```


## Open source tools

- [Jafar](https://github.com/FLAIROx/jafar): open JAX reimplementation of Genie.
- [Open-Oasis](https://github.com/etched-ai/open-oasis): open inference code and 500M checkpoint for a playable Minecraft-style world model. **Instructor demo only** (needs a large GPU).
- [DIAMOND](https://github.com/eloialonso/diamond): CS:GO model (Week 6 repo).


## Summary

- Genie learns a controllable world model from unlabelled video using three parts: a video
  tokenizer, a latent action model, and a MaskGIT-style dynamics model.
- The latent action model is an inverse dynamics model with a tiny discrete bottleneck; to
  reconstruct the next frame through only a few codes, it learns codes that behave like consistent
  controls.
- GameNGen, DIAMOND CS:GO and Oasis are real-time neural game engines trained on action-labelled play
  of a single game, using diffusion with few denoising steps.
- Autoregressive rollouts suffer from exposure bias and compounding error. Noise augmentation of the
  context during training teaches the model to correct rather than copy its own errors.
- Finite context means limited memory; Genie 2 and Genie 3 push consistency to minutes and add
  real-time play and promptable events, but are not open.


## Check your understanding

??? question "Why does the latent action model use such a small codebook?"
    The tiny bottleneck forces the codes to capture only the most important, consistent cause of change between frames, which in game videos is the player's control.

??? question "What is exposure bias in a playable world model?"
    The model is trained on real context frames but at play time receives its own generated frames, whose errors it never saw during training.

??? question "Why does Genie need no action labels while GameNGen does?"
    Genie infers latent actions from consecutive frames with its latent action model. GameNGen conditions on the real recorded actions of the game.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** What problem does Genie's latent action model solve?

- A. Internet videos have no action labels, so controllable actions must be inferred from the frames themselves
- B. Frames are too large to store
- C. Diffusion models are too slow
- D. Rewards are missing from video

??? success "Answer"
    **A.** The LAM discovers a small set of discrete actions from unlabelled video, making the model
    controllable without labels.

**Q2.** During training, what does Genie's LAM decoder receive as input?

- A. Only the next frame
- B. The past frames and the next frame
- C. A text prompt
- D. The past frames and the quantised latent action, but not the next frame

??? success "Answer"
    **D.** The decoder must reconstruct \(x_{t+1}\) without seeing it, so the information has to flow
    through the latent action code. If it could see \(x_{t+1}\) (B) the code would be useless.

**Q3.** Why do Genie's latent actions end up behaving like consistent controls (left, right, jump)?

- A. They are trained with human labels
- B. The tiny discrete bottleneck forces the codes to capture the most consistent, important source of change between frames, which in platformer games is the player's input
- C. They are hand-designed by the authors
- D. They are copied from the game engine

??? success "Answer"
    **B.** With only a few codes available, the most informative thing to transmit is the player's
    control, which explains much of the frame-to-frame change.

**Q4.** Which of the following is **not** one of Genie's three main components?

- A. A video tokenizer
- B. A latent action model
- C. A reward model
- D. A dynamics model

??? success "Answer"
    **C.** Genie has no reward model: it is an interactive environment generator, not an RL agent.

**Q5.** How did GameNGen obtain diverse training data for DOOM?

- A. It recorded the gameplay of an RL agent trained to play the game
- B. It scraped YouTube videos without actions
- C. It used random keyboard presses only
- D. It generated data with Genie

??? success "Answer"
    **A.** An agent produces action-labelled, realistic trajectories covering much of the game.

**Q6.** What is exposure bias in an autoregressive world model?

- A. The model sees too many frames during training
- B. Overexposed images in the dataset
- C. Bias in the reward function
- D. The model is trained on real context frames but at generation time conditions on its own imperfect outputs

??? success "Answer"
    **D.** The train/test mismatch in context frames lets small errors grow over the rollout.

**Q7.** What does noise augmentation do during training of a next-frame diffusion model?

- A. Adds noise to the target frame only
- B. Adds random noise to the context frames (and gives the noise level to the model), so it learns to correct corrupted inputs instead of copying their errors
- C. Removes the action conditioning
- D. Increases the number of denoising steps at play time

??? success "Answer"
    **B.** Corrupting the context during training simulates the imperfect inputs seen at play time.
    The target is already noised as part of ordinary diffusion training (A).

**Q8.** A player walks away from a house in a playable world model and returns after a long time; the house looks different. What is the most likely cause?

- A. The model's finite context window has dropped the frames showing the house, so it generates a new plausible one
- B. The game engine changed the house
- C. Noise augmentation is turned off
- D. The latent action model failed

??? success "Answer"
    **A.** There is no persistent world state beyond the context. This is the memory problem.

**Q9.** Why does Genie's dynamics model use MaskGIT-style decoding rather than generating one token at a time?

- A. MaskGIT does not need a tokenizer
- B. MaskGIT avoids the need for actions
- C. Predicting many tokens in parallel and refining over a few iterations is faster than strict token-by-token generation
- D. MaskGIT guarantees physically correct frames

??? success "Answer"
    **C.** Parallel prediction with iterative refinement reduces the number of sequential steps per
    frame.

**Q10.** Which statement about Genie 3 is accurate according to its announcement?

- A. It is open source with downloadable weights
- B. It generates interactive worlds in real time at 720p and 24 fps, staying largely consistent for several minutes, and supports text-prompted world events
- C. It is trained only on DOOM
- D. It requires action labels from a game engine for every user

??? success "Answer"
    **B.** Genie 3 is a limited research preview, not open (A), and is a general world model rather
    than a single-game engine (C).


## Further reading

- [Bruce et al. (2024), *Genie: Generative Interactive Environments*](https://arxiv.org/abs/2402.15391)
- [Valevski et al. (2024), *Diffusion Models Are Real-Time Game Engines* (GameNGen)](https://arxiv.org/abs/2408.14837)
- [Google DeepMind (2024), *Genie 2: A large-scale foundation world model* (blog)](https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/)
- [Google DeepMind (2025), *Genie 3: A new frontier for world models* (blog)](https://deepmind.google/discover/blog/genie-3-a-new-frontier-for-world-models/)
