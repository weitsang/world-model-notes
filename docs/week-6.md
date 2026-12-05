# Week 6: The Generative Toolkit: Tokenizers, Transformers and Diffusion

## Learning objectives

By the end of this week, you should be able to:

- Explain vector quantisation, the codebook and the straight-through estimator in VQ-VAE.
- State the DDPM forward and reverse processes and the noise-prediction training objective.
- Explain how a tokenizer plus Transformer (IRIS) or a frame-level diffusion model (DIAMOND) forms a world model, and compare their sampling cost.


## Scope and prerequisites

Week 2 VAEs; Transformers are reviewed in lecture. No prior diffusion knowledge is assumed.

This week is the bridge between the two halves of the course. Weeks 1–5 built world models for
**agents**, mostly with small recurrent latent models. Weeks 7–10 study large **generative** world
models of video. Both halves increasingly use the same three tools, introduced here: discrete
tokenizers, autoregressive Transformers and diffusion models.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | Discrete tokenizers: VQ-VAE, codebooks and the straight-through estimator |
| 15 min | Autoregressive Transformers over tokens |
| 25 min | Denoising diffusion: forward noising, reverse denoising and the DDPM loss |
| 20 min | Worked examples as world models: IRIS and DIAMOND |
| 10 min | Bridge to later weeks: scaling these tools to video |


## Discrete tokenizers: VQ-VAE, codebooks and the straight-through estimator

Language models predict the next **token** from a finite vocabulary, and this turns out to be an
extremely scalable recipe. To use it for images and video we need a way to turn an image into a
short sequence of discrete tokens and back. That is what the **VQ-VAE** (van den Oord, Vinyals and
Kavukcuoglu, 2017) provides.

### Vector quantisation

1. An encoder CNN maps an image \(x\) to a grid of continuous vectors \(z_e(x) \in \mathbb{R}^{h \times w \times d}\)
   (for example \(h = w = 4\) for a \(64 \times 64\) frame).
2. A **codebook** \(\{e_1, \dots, e_K\} \subset \mathbb{R}^d\) of \(K\) learned vectors (for example
   \(K = 512\)) is shared across positions.
3. Each grid vector is replaced by its **nearest** codebook entry:
   \[
       k^* = \arg\min_k \lVert z_e(x) - e_k \rVert_2, \qquad z_q(x) = e_{k^*}.
   \]
   The index \(k^*\) at each position is the **token**.
4. A decoder CNN reconstructs \(\hat x\) from the grid \(z_q(x)\).

An image becomes \(h \times w\) integers in \(\{1, \dots, K\}\), for example 16 tokens, each carrying
\(\log_2 512 = 9\) bits.

### The training loss and the straight-through estimator

The \(\arg\min\) has no useful gradient, so how does the encoder learn? The **straight-through
estimator** copies the gradient from the decoder input \(z_q\) directly to the encoder output
\(z_e\), as if quantisation were the identity in the backward pass. In code this is
`z_q = z_e + (z_q - z_e).detach()`.

The codebook gets no gradient from reconstruction through this trick, so two extra terms are added:

\[
    \mathcal{L} = \underbrace{\lVert x - \hat x \rVert^2}_{\text{reconstruction}}
    + \underbrace{\lVert \operatorname{sg}[z_e(x)] - e \rVert^2}_{\text{codebook: move codes to encoder outputs}}
    + \beta \underbrace{\lVert z_e(x) - \operatorname{sg}[e] \rVert^2}_{\text{commitment: keep encoder near its code}},
\]

with \(\beta = 0.25\) in the paper. In practice the codebook term is often replaced by an
exponential moving average update of each code towards the encoder outputs assigned to it.

!!! warning "Codebook collapse"
    A common failure is that only a few codes are ever chosen, wasting the vocabulary. Remedies
    include EMA updates, resetting dead codes to random encoder outputs, and lower-dimensional or
    normalised codes. Later tokenizers (used in Weeks 9 and 10) often replace the learned codebook
    with fixed scalar quantisation of each dimension.

The KL term of a regular VAE disappears: with a uniform prior over \(K\) codes the KL is a constant
\(\log K\). After training, the prior over token sequences is learned separately, which is exactly
the job of the next section.


## Autoregressive Transformers over tokens

Once frames are token sequences, a world model can be a **sequence model** that predicts the next
token given all previous ones, just as a language model predicts the next word.

\[
    p(x_{1:N}) = \prod_{i=1}^{N} p(x_i \mid x_{<i}).
\]

A decoder-only **Transformer** implements this. Quick review:

- Each token is embedded as a vector, plus a positional embedding.
- **Self-attention** lets each position compute a weighted average of earlier positions'
  value vectors, with weights \(\operatorname{softmax}(QK^\top / \sqrt{d})\). A **causal mask** stops
  positions attending to the future.
- Stacked attention and MLP blocks produce, at each position, a softmax over the vocabulary for
  the next token. Training is cross-entropy on all positions in parallel.

For a world model the sequence interleaves frames and actions:

```text
[ z_0^1 z_0^2 ... z_0^16 | a_0 | z_1^1 z_1^2 ... z_1^16 | a_1 | ... ]
       frame 0 tokens            frame 1 tokens
```

Predicting the next frame means generating its 16 tokens **one at a time**, each conditioned on all
earlier tokens and actions. Rewards and episode ends can be predicted from the last position of
each frame. The Transformer's attention gives it direct access to many past frames, unlike the
fixed-size memory of an RNN.

**Cost.** Generating one frame of \(N\) tokens takes \(N\) sequential forward passes (with key-value
caching, each is cheap). That is fine for 16 tokens, but a high-resolution video frame can need
thousands of tokens.


## Denoising diffusion: forward noising, reverse denoising and the DDPM loss

Diffusion models generate data by learning to **reverse a gradual noising process**. They now
produce the highest-quality images and videos, and Weeks 8–10 rely on them.

### Forward process

Fix a noise schedule \(\beta_1, \dots, \beta_T\) (Ho, Jain and Abbeel use \(T = 1000\), with \(\beta_t\)
increasing linearly from \(10^{-4}\) to \(0.02\)). Starting from a data sample \(x_0\), add a little
Gaussian noise at each step:

\[
    q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_t}\, x_{t-1},\ \beta_t I\right).
\]

With \(\alpha_t = 1 - \beta_t\) and \(\bar\alpha_t = \prod_{s=1}^{t} \alpha_s\), composing Gaussians gives
a closed form for jumping straight to any step:

\[
    q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar\alpha_t}\, x_0,\ (1-\bar\alpha_t) I\right)
    \quad\Longleftrightarrow\quad
    x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I).
\]

As \(t \to T\), \(\bar\alpha_t \to 0\) and \(x_T\) is essentially pure noise.

### Reverse process and training objective

To generate, we start from \(x_T \sim \mathcal{N}(0, I)\) and step backwards with a learned Gaussian
\(p_\theta(x_{t-1} \mid x_t)\). DDPM parameterises its mean through a network
\(\epsilon_\theta(x_t, t)\) that **predicts the noise** contained in \(x_t\). The full variational
bound simplifies to a remarkably simple loss:

\[
    \mathcal{L}(\theta) =
    \mathbb{E}_{x_0, \epsilon, t}
    \left\lVert \epsilon - \epsilon_\theta\!\left(\sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\, \epsilon,\ t\right) \right\rVert^2,
\]

with \(t\) uniform over \(\{1, \dots, T\}\). Training is: pick an image, pick a random noise level,
noise the image, and regress the noise. One sampling step is

\[
    x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\, \epsilon_\theta(x_t, t)\right) + \sigma_t z,
    \qquad z \sim \mathcal{N}(0, I).
\]

**Conditioning.** To make a world model, condition the denoiser on context: \(\epsilon_\theta(x_t, t, c)\),
where \(c\) contains past frames and the action. The model then samples the next frame given the
past and the action.

**Cost.** Sampling needs many sequential network evaluations (1,000 in the original DDPM). Later
samplers and formulations, such as DDIM and the EDM framework of Karras et al., reduce this to
tens or even a handful of steps, which matters greatly for interactive world models.

!!! tip "Why diffusion rather than a VAE decoder?"
    A VAE with a Gaussian decoder averages over uncertainty and produces blurry samples. Diffusion
    models represent complex, multimodal distributions over images and produce sharp samples,
    because each denoising step only has to model a small, nearly Gaussian change.


## Worked examples as world models: IRIS and DIAMOND

Both examples are agents trained entirely in imagination on **Atari 100k**, the same benchmark as
EfficientZero in Week 5, so we can compare them directly.

### IRIS: tokenizer + Transformer

Micheli, Alonso and Fleuret's **IRIS** (2022) builds a world model from the two tools above.

1. A discrete autoencoder (VQ-VAE style) turns each \(64 \times 64\) frame into 16 tokens from a
   vocabulary of 512.
2. A GPT-style Transformer takes the interleaved sequence of frame tokens and actions and predicts
   the next frame's tokens autoregressively, plus reward and episode termination.
3. An actor-critic, as in Dreamer, is trained on imagined trajectories. Unlike Dreamer, the policy
   acts on **reconstructed frames**, decoded from imagined tokens.

IRIS reached a mean human-normalised score of 1.046 on Atari 100k and beat human players on 10 of
26 games, establishing that a Transformer-based world model can be highly sample efficient.

### DIAMOND: diffusion in pixel space

Alonso et al.'s **DIAMOND** (2024) takes a different view: compressing a frame to 16 tokens can
throw away small details that matter, such as a distant enemy or a bullet. DIAMOND instead uses a
**diffusion model that directly generates the next frame in pixel space**, conditioned on the
previous few frames and actions. Separate small networks predict reward and termination.

Making diffusion work as a world model required design choices that keep sampling cheap and stable
over long autoregressive rollouts. The paper found the EDM formulation more stable than DDPM when
using very few denoising steps per frame, which keeps imagination affordable. DIAMOND reached a
mean human-normalised score of 1.46 on Atari 100k, a new best for agents trained entirely in a
world model at the time. The authors also trained the same architecture on recorded
*Counter-Strike: Global Offensive* gameplay to produce a playable neural game engine, previewing
Week 9.

### Comparing sampling cost

| | IRIS | DIAMOND |
| --- | --- | --- |
| State representation | 16 discrete tokens per frame | Full-resolution pixels |
| Generator | Autoregressive Transformer | Conditional diffusion (U-Net denoiser) |
| Sequential steps per frame | One per token (16) | One per denoising step (a few) |
| Strength | Long context via attention; well-understood scaling | Keeps visual detail; sharp frames |
| Weakness | Tokenizer may drop small but important details | Each step is a full-image network pass; error can accumulate over long rollouts |
| Atari 100k mean HNS | 1.046 | 1.46 |

The headline lesson of DIAMOND's title, *Visual Details Matter in Atari*, is that the fidelity of the
world model's observations directly affects how well an agent trained inside it performs.


## Bridge to later weeks: scaling these tools to video

The same toolkit, scaled up by orders of magnitude, underlies the generative world models in the
rest of the course.

- **Video tokenizers** compress space *and* time (Week 9 Genie, Week 10 Cosmos), often with
  continuous latents for diffusion or discrete tokens for autoregressive models.
- **Latent diffusion**: run diffusion in a tokenizer's continuous latent space rather than on pixels,
  which is far cheaper for video (Weeks 8 and 10).
- **Transformer denoisers** (diffusion transformers) replace the U-Net and scale like language
  models (Weeks 8–10).
- **Autoregressive rollout** of a frame-level model is the basis of every playable world model,
  together with its central problem: errors accumulate frame by frame (Week 9).


## Key equation

The simplified DDPM objective trains a network to predict the added noise:

\[
    \mathcal{L}(\theta) =
    \mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}, t}
    \left\| \boldsymbol{\epsilon} -
      \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol{\epsilon},\, t\right)
    \right\|^2 .
\]

The VQ-VAE objective with straight-through gradients is

\[
    \mathcal{L} = \lVert x - \hat x \rVert^2 + \lVert \operatorname{sg}[z_e] - e \rVert^2 + \beta \lVert z_e - \operatorname{sg}[e] \rVert^2 .
\]


## Code sketch

```bash
git clone https://github.com/eloialonso/diamond
cd diamond
# Follow the README to play an Atari or CS:GO world model interactively
```

Vector quantisation with a straight-through estimator (PyTorch):

```python
def quantise(z_e, codebook, beta=0.25):            # z_e: (B, N, d), codebook: (K, d)
    d2 = torch.cdist(z_e, codebook.unsqueeze(0))    # distances to every code
    idx = d2.argmin(-1)                             # tokens: (B, N)
    z_q = codebook[idx]
    loss = F.mse_loss(z_q, z_e.detach()) + beta * F.mse_loss(z_e, z_q.detach())
    z_q = z_e + (z_q - z_e).detach()                # straight-through
    return z_q, idx, loss
```

A DDPM training step with Hugging Face Diffusers:

```python
from diffusers import DDPMScheduler, UNet2DModel
sched = DDPMScheduler(num_train_timesteps=1000)
unet = UNet2DModel(sample_size=64, in_channels=3, out_channels=3)
noise = torch.randn_like(x0)
t = torch.randint(0, 1000, (x0.shape[0],))
xt = sched.add_noise(x0, noise, t)
loss = F.mse_loss(unet(xt, t).sample, noise)
```


## Open source tools

- [IRIS](https://github.com/eloialonso/iris): official code.
- [DIAMOND](https://github.com/eloialonso/diamond): includes playable Atari and CS:GO world models.
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers): for the diffusion worked example.


## Summary

- VQ-VAE turns images into discrete tokens by snapping encoder outputs to the nearest codebook
  vector; it trains with reconstruction, codebook and commitment losses and the straight-through
  estimator.
- An autoregressive Transformer over interleaved frame tokens and actions is a world model: it
  predicts the next frame one token at a time.
- DDPM noises data with a fixed Gaussian process and learns to reverse it by predicting the noise;
  sampling takes many sequential denoising steps, which modern samplers reduce.
- IRIS (tokenizer + Transformer) and DIAMOND (pixel-space diffusion) are agent world models built
  from these tools; DIAMOND shows that preserving visual detail improves agent performance.
- The same components, scaled to video, power the generative world models of Weeks 8–10.


## Check your understanding

??? question "Why does VQ-VAE need the straight-through estimator?"
    Choosing the nearest codebook vector is not differentiable. The estimator copies the decoder's gradient straight to the encoder output, skipping the quantisation step.

??? question "What is lost when frames are compressed into a small number of discrete tokens?"
    Small but important details, such as a distant enemy or a score digit, may be dropped, which can mislead an agent trained in imagination.

??? question "How does a diffusion model become a world model?"
    Condition the denoiser on past frames and the current action, so that sampling produces the next frame given history and action.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** In a VQ-VAE, what is a "token"?

- A. The continuous encoder output at one grid position
- B. The index of the nearest codebook vector at one grid position
- C. A pixel of the reconstructed image
- D. The commitment loss value

??? success "Answer"
    **B.** Quantisation replaces each encoder vector with its nearest codebook entry, and the
    entry's index is the discrete token.

**Q2.** A frame is encoded to a \(4 \times 4\) grid with a codebook of 512 entries. How many bits does the token representation of the frame carry at most?

- A. 16
- B. 512
- C. 144
- D. 8,192

??? success "Answer"
    **C.** 16 positions × \(\log_2 512 = 9\) bits = 144 bits. This tiny budget is why small details
    can be lost.

**Q3.** What does the commitment term \(\beta\lVert z_e - \operatorname{sg}[e]\rVert^2\) do?

- A. Moves codebook vectors towards encoder outputs
- B. Trains the decoder to reconstruct the image
- C. Encourages the codebook to be used uniformly
- D. Keeps encoder outputs close to their chosen code so they do not drift away from the codebook

??? success "Answer"
    **D.** The stop-gradient on \(e\) means this term updates only the encoder. The other codebook
    term (with stop-gradient on \(z_e\)) moves codes towards encoder outputs (A).

**Q4.** In the forward diffusion process, what is the distribution of \(x_t\) given \(x_0\)?

- A. \(\mathcal{N}(\sqrt{\bar\alpha_t}\, x_0,\ (1-\bar\alpha_t) I)\)
- B. \(\mathcal{N}(x_0, \beta_t I)\)
- C. \(\mathcal{N}(0, I)\) for every \(t\)
- D. Uniform over all images

??? success "Answer"
    **A.** Composing the per-step Gaussians gives this closed form, which lets training jump
    straight to any noise level. Only as \(t \to T\) does it approach \(\mathcal{N}(0, I)\) (C).

**Q5.** What does the network \(\epsilon_\theta(x_t, t)\) in DDPM learn to predict?

- A. The clean image \(x_0\) directly
- B. The timestep \(t\)
- C. The noise \(\epsilon\) that was added to produce \(x_t\)
- D. The class label of the image

??? success "Answer"
    **C.** DDPM's simplified objective is a regression onto the added noise. Predicting \(x_0\) (A)
    is an equivalent alternative parameterisation, but not the one in the DDPM loss.

**Q6.** Why is sampling from a DDPM slow compared with one forward pass of a VAE decoder?

- A. It requires many sequential denoising steps, each a full network evaluation
- B. The network is trained with reinforcement learning
- C. It must first encode a real image
- D. It uses a codebook lookup at every pixel

??? success "Answer"
    **A.** The original DDPM used 1,000 steps. Faster samplers reduce the count, but sampling stays
    sequential.

**Q7.** How does IRIS generate the next frame in imagination?

- A. By running a diffusion model in pixel space
- B. By predicting the frame's tokens one at a time with a Transformer conditioned on earlier tokens and actions, then decoding them
- C. By copying the last real frame
- D. By running a Kalman filter

??? success "Answer"
    **B.** IRIS combines a discrete autoencoder with an autoregressive Transformer. Pixel-space
    diffusion (A) is DIAMOND's approach.

**Q8.** What is the main argument of the DIAMOND paper for generating frames in pixel space with diffusion?

- A. Diffusion models need no training data
- B. Pixel space is always cheaper than token space
- C. Compressing to a few discrete tokens can lose small visual details that matter for the agent, and better visual detail improved agent performance
- D. Transformers cannot model sequences of frames

??? success "Answer"
    **C.** The title says it: visual details matter. Pixel-space diffusion is *more* expensive per
    step (B), and IRIS shows Transformers can model frame sequences (D).

**Q9.** For IRIS with 16 tokens per frame and DIAMOND with a few denoising steps per frame, what determines the number of sequential network passes needed to imagine one frame?

- A. For IRIS the number of tokens per frame; for DIAMOND the number of denoising steps
- B. For both, the number of pixels in the frame
- C. For both, the size of the replay buffer
- D. For IRIS the codebook size; for DIAMOND the image resolution

??? success "Answer"
    **A.** An autoregressive Transformer emits one token per pass, so 16 passes per frame. A
    diffusion model runs one full-image denoiser pass per step. Codebook size (D) affects the
    softmax width, not the number of passes.

**Q10.** Which statement best describes how the tools from this week are used in later generative world models?

- A. They are abandoned in favour of Kalman filters
- B. They are scaled up: video tokenizers, latent diffusion and Transformer-based denoisers or autoregressive models trained on large video datasets
- C. Only VQ-VAE is used, without any generative prior
- D. They are used only for reward prediction

??? success "Answer"
    **B.** Weeks 8–10 build on video tokenizers, latent diffusion and Transformers at much larger
    scale.


## Further reading

- [van den Oord, Vinyals and Kavukcuoglu (2017), *Neural Discrete Representation Learning* (VQ-VAE)](https://arxiv.org/abs/1711.00937)
- [Ho, Jain and Abbeel (2020), *Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239)
- [Micheli, Alonso and Fleuret (2022), *Transformers are Sample-Efficient World Models* (IRIS)](https://arxiv.org/abs/2209.00588)
- [Alonso et al. (2024), *Diffusion for World Modeling: Visual Details Matter in Atari* (DIAMOND)](https://arxiv.org/abs/2405.12399)
- [Optional: Robine et al. (2023), *Transformer-based World Models Are Happy With 100k Interactions* (TWM)](https://arxiv.org/abs/2303.07109)
