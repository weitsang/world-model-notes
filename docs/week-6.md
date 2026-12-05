# Week 6: Tokens, Transformers and Diffusion

## Learning objectives

By the end of this week, you should be able to:

- Explain how vector quantisation turns an image into discrete tokens, and diagnose codebook
  collapse. *(understand, analyse)*
- Predict the number of sequential network evaluations needed to generate a frame with an
  autoregressive model over tokens and with a diffusion model. *(apply)*
- Derive the closed-form forward process of a diffusion model and explain why iterative denoising
  produces samples where a single regression produces an average. *(apply, analyse)*
- Compare a token-based and a pixel-based generative world model in terms of preserved detail and
  sampling cost, and choose one for a stated task. *(evaluate)*

## Scope and prerequisites

Week 2 (VAEs and the ELBO), Week 4 (learning in imagination, the straight-through estimator) and
basic familiarity with neural network layers. Transformers are reviewed briefly; no prior
knowledge of diffusion is assumed.

The five weeks so far built world models for agents with small recurrent latent models. The
generative and representation-space world models of Weeks 7 to 11 are built from three further
tools, introduced here: discrete tokenizers, autoregressive Transformers and diffusion models.

## Before this week

??? question "In a VAE, which term of the ELBO makes it possible to generate new images by decoding prior samples?"
    The KL term, which keeps the encoder's distributions close to the prior, so that a sample from
    the prior lands where the decoder has been trained (Week 2).

??? question "Why is a single Gaussian a poor latent distribution for an event that either happens or does not?"
    A single Gaussian places its mass around one mean. Two distinct outcomes are better described
    by a distribution with two modes, such as a categorical (Week 4).

## Vector quantisation: images as tokens

Language models predict the next **token** from a finite vocabulary, and that recipe scales very
well. Using it for images and video requires turning an image into a short sequence of discrete
tokens and back.

A **vector-quantised autoencoder** does this in four steps.

1. An encoder network maps an image \(x\) to a grid of continuous vectors, for example a
   \(4 \times 4\) grid of \(d\)-dimensional vectors \(u_{ij}\) for a \(64 \times 64\) frame.
2. A **codebook** \(\mathcal{C} = \{c_1, \dots, c_{\lvert\mathcal{C}\rvert}\}\) of learned
   \(d\)-dimensional vectors (for example \(\lvert\mathcal{C}\rvert = 512\)) is shared by all grid
   positions.
3. Each grid vector is replaced by its **nearest** code:
   \[
       k^*_{ij} = \arg\min_k \lVert u_{ij} - c_k \rVert_2, \qquad \text{quantised vector } c_{k^*_{ij}} .
   \]
   The index \(k^*_{ij}\) is the **token** at that position.
4. A decoder network reconstructs \(\hat x\) from the grid of quantised vectors.

The image becomes 16 integers, each one of 512 values, so it is described by
\(16 \times \log_2 512 = 144\) bits.

### Training through a non-differentiable choice

The nearest-code choice has no useful gradient. The **straight-through estimator** (as in Week 4)
copies the gradient arriving at the decoder's input directly to the encoder's output, as if
quantisation were the identity in the backward pass. In code:
`q = u + (q - u).detach()`, whose value is `q` but whose gradient is that of `u`.

The codebook receives no gradient through this path, so two terms are added to the
reconstruction loss:

\[
    \mathcal{L} = \lVert x - \hat x \rVert^2
    + \lVert \operatorname{sg}(u) - c_{k^*} \rVert^2
    + w_c \lVert u - \operatorname{sg}(c_{k^*}) \rVert^2 .
\]

The second term moves each selected code towards the encoder outputs assigned to it; the third,
the **commitment** term with weight \(w_c\) (0.25 in the original work), keeps the encoder outputs
close to their codes so that they do not drift away. In practice the second term is often replaced
by a moving-average update of each code towards its assigned encoder outputs.

!!! warning "Codebook collapse"
    A code that is never the nearest to any encoder output receives no update and stays unused.
    Training can end with only a few dozen of 512 codes in use, which reduces the number of
    distinct tokens and the detail that tokens can carry. Remedies include moving-average updates,
    resetting unused codes to random encoder outputs, and low-dimensional or normalised codes.
    Week 10 describes a quantiser with no learned codebook at all.

??? note "Source: vector-quantised autoencoders"
    A. van den Oord, O. Vinyals and K. Kavukcuoglu, "Neural Discrete Representation Learning",
    NeurIPS 2017, [arXiv:1711.00937](https://arxiv.org/abs/1711.00937).

## Autoregressive models over tokens

Once frames are token sequences, a world model can be a **sequence model** that predicts each token
from all previous ones, as a language model predicts the next word:

\[
    p(x_1, \dots, x_L) = \prod_{i=1}^{L} p(x_i \mid x_1, \dots, x_{i-1}).
\]

A decoder-only **Transformer** implements this product. Each token is embedded as a vector plus a
position embedding. In **self-attention**, every position forms a weighted average of the vectors
at earlier positions, with weights given by a softmax of scaled dot products between a "query"
vector at the current position and "key" vectors at the earlier ones; a **causal mask** prevents
any position from attending to later positions. Stacked attention and feed-forward layers produce,
at every position, a softmax over the vocabulary for the next token, and training applies the
cross-entropy loss at all positions in parallel.

For a world model, the sequence interleaves the tokens of each frame with the action taken after
it.

![The tokens of each frame are followed by an action token; each token is predicted from all earlier tokens.](assets/figures/w6-tokens.svg)

Predicting the next frame means generating its tokens **one at a time**, each conditioned on all
earlier tokens and actions. Rewards and episode ends can be predicted from the position after each
frame's last token. Attention gives the model direct access to many earlier frames, unlike the
fixed-size memory of a recurrent network.

**Cost.** A frame of \(L\) tokens requires \(L\) sequential network evaluations. Caching the
intermediate results of earlier positions makes each evaluation cheap, but the evaluations cannot
run in parallel. Sixteen tokens per frame is affordable; a high-resolution frame may need
thousands.

??? note "Source: Transformers"
    A. Vaswani et al., "Attention Is All You Need", NeurIPS 2017,
    [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).

## Denoising diffusion

A **diffusion model** generates data by learning to reverse a gradual noising process. Diffusion
models produce the highest-quality images and videos available, and Weeks 8 to 10 rely on them.

![The forward process adds noise step by step; the learned reverse process removes it.](assets/figures/w6-diffusion.svg)

### The forward process

Fix a **noise schedule** \(\beta_1, \dots, \beta_N\) (for example \(N = 1000\), with \(\beta_n\) rising
linearly from \(10^{-4}\) to \(0.02\)). Starting from a data sample \(x_0\), add a little Gaussian noise
at each step:

\[
    q(x_n \mid x_{n-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_n}\, x_{n-1},\ \beta_n I\right).
\]

The index \(n\) counts noise steps, not time in the environment. With \(\alpha_n = 1 - \beta_n\) and
\(\bar\alpha_n = \prod_{m=1}^{n} \alpha_m\), composing the Gaussian steps gives a closed form for jumping
directly to any step:

\[
    x_n = \sqrt{\bar\alpha_n}\, x_0 + \sqrt{1-\bar\alpha_n}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I).
\]

As \(n \to N\), \(\bar\alpha_n \to 0\), and \(x_N\) is essentially pure noise.

!!! example "Worked example: halfway along the schedule"
    Suppose \(\bar\alpha_n = 0.25\) at some step. Then \(x_n = 0.5\, x_0 + \sqrt{0.75}\, \epsilon \approx 0.5\, x_0 + 0.87\, \epsilon\).
    The signal has been halved and the noise is larger than the signal; for a pixel value of
    \(x_0 = 1\), a typical \(x_n\) lies anywhere between about \(-1.2\) and \(2.2\).

### The reverse process and the training loss

To generate, start from \(x_N \sim \mathcal{N}(0, I)\) and step backwards with a learned Gaussian
\(p_\theta(x_{n-1} \mid x_n)\). The standard parameterisation uses a network
\(\epsilon_\theta(x_n, n)\) that **predicts the noise** contained in \(x_n\). The variational bound
simplifies to

\[
    \mathcal{L}(\theta) =
    \mathbb{E}_{x_0, \epsilon, n}
    \left\lVert \epsilon - \epsilon_\theta\!\left(\sqrt{\bar\alpha_n}\, x_0 + \sqrt{1-\bar\alpha_n}\, \epsilon,\ n\right) \right\rVert^2,
\]

with \(n\) uniform over \(\{1, \dots, N\}\). Training is: take a data sample, choose a random noise
level, add noise, and regress the noise. One sampling step is

\[
    x_{n-1} = \frac{1}{\sqrt{\alpha_n}}\left(x_n - \frac{\beta_n}{\sqrt{1-\bar\alpha_n}}\, \epsilon_\theta(x_n, n)\right) + \sigma_n \xi,
    \qquad \xi \sim \mathcal{N}(0, I).
\]

### Why many small steps produce samples, not averages

A network trained with squared error predicts an **average**. If it were asked to map pure noise to
a clean image in one step, it would predict the average of all images consistent with that noise,
which for noise that carries no information is the average image: a blur. Each denoising step, by
contrast, removes only a small amount of noise, and the distribution of the slightly less noisy
\(x_{n-1}\) given \(x_n\) is close to Gaussian, which the network's averaged prediction describes well.
Over many steps the sample commits gradually to one mode of the data. The runnable example shows
both behaviours on one-dimensional data with two modes.

**Conditioning.** A diffusion model becomes a world model when its denoiser also receives context:
\(\epsilon_\theta(x_n, n, c)\), where \(c\) contains past frames and the action. Sampling then
generates the next frame given the history and the action.

**Cost.** Sampling needs one network evaluation per denoising step, and the steps are sequential
(1,000 in the original formulation). Deterministic samplers and better parameterisations reduce
this to tens of steps, and with care to a few; with too few steps, each step must make a large,
far-from-Gaussian change, and samples degrade towards the average.

??? note "Source: denoising diffusion"
    J. Ho, A. Jain and P. Abbeel, "Denoising Diffusion Probabilistic Models", NeurIPS 2020,
    [arXiv:2006.11239](https://arxiv.org/abs/2006.11239). Deterministic sampling with fewer steps:
    J. Song, C. Meng and S. Ermon, "Denoising Diffusion Implicit Models", ICLR 2021,
    [arXiv:2010.02502](https://arxiv.org/abs/2010.02502). A design study of samplers and
    parameterisations: T. Karras, M. Aittala, T. Aila and S. Laine, "Elucidating the Design Space of
    Diffusion-Based Generative Models", NeurIPS 2022, [arXiv:2206.00364](https://arxiv.org/abs/2206.00364).

## Detail versus sampling cost in generative world models

The two generators lead to two designs of world model for agents that learn in imagination, and
both have been evaluated on the Atari 100k benchmark (100,000 agent steps, about two hours of play
per game).

**Tokens and a Transformer.** A vector-quantised autoencoder turns each \(64 \times 64\) frame into 16
tokens from a vocabulary of 512; a Transformer over the interleaved frame and action tokens predicts
the next frame's tokens, the reward and the episode end; an actor-critic is trained on imagined
trajectories, acting on frames decoded from the imagined tokens.

**Diffusion in pixel space.** A diffusion model generates the next frame directly in pixels,
conditioned on the previous few frames and the action; separate small networks predict the reward
and the episode end. Keeping imagination affordable requires a sampler that remains stable with
very few denoising steps per frame.

| | Tokens and a Transformer | Diffusion in pixel space |
| --- | --- | --- |
| Representation of a frame | 16 discrete tokens | full-resolution pixels |
| Sequential evaluations per frame | one per token (16) | one per denoising step (a few) |
| Strength | long context through attention; well-understood scaling | keeps small visual details; sharp frames |
| Weakness | the tokenizer may discard small details that matter | each step processes the whole image; errors can accumulate over long rollouts |

The comparison shows a general point: the fidelity of the imagined observations limits the agent
trained on them. A 16-token code can discard a projectile two pixels wide; an agent that never sees
it in imagination never learns to dodge it.

??? note "Source: token-based and diffusion-based agent world models"
    V. Micheli, E. Alonso and F. Fleuret, "Transformers are Sample-Efficient World Models", ICLR
    2023, [arXiv:2209.00588](https://arxiv.org/abs/2209.00588) (IRIS: mean human-normalised score
    1.046 on Atari 100k, above human players on 10 of 26 games). E. Alonso, A. Jelley, V. Micheli,
    A. Kanervisto, A. Storkey, T. Pearce and F. Fleuret, "Diffusion for World Modeling: Visual
    Details Matter in Atari", NeurIPS 2024, [arXiv:2405.12399](https://arxiv.org/abs/2405.12399)
    (DIAMOND: mean human-normalised score 1.46, the best result at the time for agents trained
    entirely in a world model; it found the EDM parameterisation more stable than DDPM with few
    denoising steps).

These components, scaled up, underlie the rest of the course: video tokenizers that compress
space and time (Weeks 9 and 10), diffusion in a tokenizer's continuous latent space rather than on
pixels (Weeks 8 and 10), Transformers as denoisers, and frame-by-frame rollout with its
accumulating errors (Week 9).

## Runnable example: diffusion in one dimension

The program below is runnable with NumPy alone:
[week6_diffusion_1d.py](examples/week6_diffusion_1d.py). The data has two modes, at \(-2\) and \(+2\),
each with standard deviation 0.3. For such data the best possible noise predictor has an exact
formula, so the program needs no training and isolates the behaviour of the forward process and the
sampler.

```python
--8<-- "week6_diffusion_1d.py"
```

Output:

```text
1. Forward process: x_n = sqrt(alpha_bar) x_0 + sqrt(1 - alpha_bar) noise
   step    1: signal weight 1.000, std of x_n 2.03
   step  101: signal weight 0.946, std of x_n 1.95
   step  301: signal weight 0.628, std of x_n 1.50
   step 1000: signal weight 0.006, std of x_n 1.00

2. Samples from pure noise with different numbers of denoising steps
   1000 steps: 95.9% within 0.6 of a mode, 50.5% positive, spread of the positive samples 0.30
     50 steps: 95.8% within 0.6 of a mode, 50.4% positive, spread of the positive samples 0.28
     10 steps: 96.1% within 0.6 of a mode, 50.0% positive, spread of the positive samples 0.26
      2 steps:  0.0% within 0.6 of a mode, 49.4% positive, spread of the positive samples 0.02
      1 steps:  0.0% within 0.6 of a mode, 50.4% positive, spread of the positive samples 0.02

3. One regression step from pure noise to the expected clean value
   mean |x| = 0.021: every output is close to 0, between the modes
```

By step 1000 the data is indistinguishable from standard noise. With 1,000, 50 or 10 steps the
sampler recovers both modes in equal proportions and with about the right spread. With 1 or 2
steps every sample lands near 0, between the modes, which is the average that a single regression
produces (part 3). The exact predictor makes 10 steps sufficient here; a learned network has errors
at every step, and in practice needs more steps or a sampler designed for few steps.

## Practice problems

??? question "Problem 1: an unbalanced mixture"
    Change the data in `week6_diffusion_1d.py` so that 90% of samples come from the mode at \(+2\)
    (adjust the weights in `eps_hat` and in the forward-process data).

    1. Predict the fraction of positive samples with 1,000 steps and with 2 steps, and the value
       that the one-step regression returns.
    2. Run it and compare.
    3. Explain what your result implies for a one-step world model of an event that happens 10% of
       the time.

??? question "Problem 2: choosing a generator under a budget"
    An interactive world model of a game must produce 20 frames per second, and one network
    evaluation takes 10 ms on the available hardware. The game's frames contain small, fast objects
    that decide whether the player survives.

    Compare a tokenizer-and-Transformer design with 64 tokens per frame and a pixel-space diffusion
    design. For each, compute the number of sequential evaluations that the budget allows per frame,
    state whether the design fits, and identify the risk to the small objects. Propose one change
    that would make your preferred design fit.

## Summary

- A vector-quantised autoencoder maps each grid vector of an image to its nearest code, so an image
  becomes a short sequence of tokens. It trains with reconstruction, codebook and commitment terms
  and the straight-through estimator; unused codes can collapse the vocabulary.
- An autoregressive Transformer over interleaved frame and action tokens is a world model that
  predicts the next frame one token at a time; generating a frame of \(L\) tokens takes \(L\)
  sequential evaluations.
- A diffusion model adds noise by a fixed schedule and learns to remove it by predicting the noise.
  Many small denoising steps commit to one mode; a single regression gives the average. Sampling
  cost is one evaluation per step.
- Conditioning the denoiser on past frames and the action turns it into a world model.
- Token-based world models are cheaper per frame but can discard small details; pixel-space
  diffusion keeps them at a higher cost per step. The fidelity of imagined observations limits the
  agent trained on them.

## Check your understanding

??? question "Why does a vector-quantised autoencoder need the straight-through estimator?"
    Choosing the nearest code has no useful gradient. The estimator passes the decoder's gradient
    directly to the encoder's output, as if quantisation were the identity.

??? question "What can be lost when frames are compressed into a few discrete tokens?"
    Small but decisive details, such as a distant enemy or a projectile, which can mislead an agent
    trained in imagination.

??? question "How does a diffusion model become a world model?"
    Its denoiser is conditioned on past frames and the action, so that sampling produces the next
    frame given the history and the action.

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** A tokenizer encodes each frame as a \(4 \times 4\) grid of tokens from a codebook of 512 codes. How many bits describe one frame?

- A. 144 bits
- B. 16 bits
- C. 8192 bits
- D. 9 bits

??? success "Answer"
    **A.** Each token is one of 512 values, which takes \(\log_2 512 = 9\) bits, and there are 16
    tokens: \(16 \times 9 = 144\).

    - B: This counts one bit per token, as if each token had only two possible values.
    - C: This multiplies the number of tokens by the codebook size instead of by its logarithm.
    - D: This is the information in a single token, not in the whole grid.

**Q2.** The nearest-code choice in a vector-quantised autoencoder has no useful gradient, yet the encoder still learns from the reconstruction loss. How?

- A. The codebook term in the loss sends the reconstruction gradient to the encoder
- B. The encoder is trained only by the commitment term, never by reconstruction
- C. The backward pass copies the decoder-input gradient onto the encoder output
- D. The quantisation step is replaced by a softmax during the whole of training

??? success "Answer"
    **C.** The straight-through estimator treats quantisation as the identity in the backward pass,
    so the gradient at the decoder's input reaches the encoder's output unchanged.

    - A: The codebook term has a stop-gradient on the encoder output; it moves codes, not the encoder.
    - B: The commitment term does train the encoder, but reconstruction is the main signal and it
      reaches the encoder through the straight-through path.
    - D: Training uses hard nearest-code choices in the forward pass; a softmax relaxation is a
      different method.

**Q3.** After training, a tokenizer with 512 codes uses only 12 of them, and its reconstructions lose fine detail. What is the most likely cause?

- A. Codes that are never selected receive no updates, so they stay unused
- B. The commitment weight is too small, so the encoder ignores the codebook
- C. A codebook of 512 is too small to represent the frames of any game
- D. The decoder is too weak to turn the 12 codes into sharp frames

??? success "Answer"
    **A.** This is codebook collapse. Only selected codes are moved, so unused codes never become
    competitive, and the effective vocabulary shrinks to 12 values.

    - B: A small commitment weight lets encoder outputs drift, but it does not explain why most codes
      are never chosen.
    - C: The other 500 codes are available but unused; the size of the codebook is not the
      limitation.
    - D: With only 12 distinct tokens, the information is missing before the decoder sees it.

**Q4.** A token-based world model is upgraded from 16 tokens per frame to 256 tokens per frame. How does the number of sequential network evaluations needed to generate one frame change?

- A. It stays the same, because attention processes the whole frame at once
- B. It doubles, because every token now has twice as many neighbours
- C. It grows by a factor of 16, because tokens are generated one at a time
- D. It falls, because longer sequences let caching skip more evaluations

??? success "Answer"
    **C.** An autoregressive model generates each token conditioned on the previous ones, so a frame
    of \(L\) tokens needs \(L\) sequential evaluations: 256 instead of 16.

    - A: Attention processes all positions in parallel during training, when the whole sequence is
      known; during generation the tokens do not exist yet.
    - B: The number of evaluations depends on the number of tokens, not on neighbourhoods.
    - D: Caching makes each evaluation cheaper but does not remove any of them.

**Q5.** At some noise step \(\bar\alpha_n = 0.25\). Which expression gives \(x_n\) in terms of the clean sample and fresh noise?

- A. \(0.25\, x_0 + 0.75\, \epsilon\)
- B. \(0.5\, x_0 + 0.87\, \epsilon\)
- C. \(0.75\, x_0 + 0.25\, \epsilon\)
- D. \(0.5\, x_0 + 0.5\, \epsilon\)

??? success "Answer"
    **B.** \(x_n = \sqrt{\bar\alpha_n}\, x_0 + \sqrt{1 - \bar\alpha_n}\, \epsilon = 0.5\, x_0 + \sqrt{0.75}\, \epsilon\),
    and \(\sqrt{0.75} \approx 0.87\).

    - A: This uses the variances as the coefficients instead of their square roots.
    - C: This swaps the roles of signal and noise and also omits the square roots.
    - D: This takes the square root of the signal weight but forgets that the coefficients'
      squares must sum to 1.

**Q6.** For data with two modes, at \(-2\) and \(+2\), why does a diffusion sampler produce samples near the modes, while a single regression from noise produces values near 0?

- A. The sampler uses a much larger network than the regression model does
- B. Each small step is nearly Gaussian, so the sampler commits to one mode
- C. The sampler is trained on more data, so it has seen both of the two modes
- D. The regression model is trained without noise, so it cannot handle it

??? success "Answer"
    **B.** Squared-error regression predicts an average. Over a small step the average is a good
    description, and the sample moves gradually towards one mode; over the whole distance from noise
    to data, the average of the two modes is 0.

    - A: In the runnable example both use the same exact predictor; size is not the reason.
    - C: Both are fitted to the same data distribution; the difference is how many steps divide the
      task.
    - D: The one-step regression in the example takes pure noise as input; it handles noise but
      averages over the outcomes.

**Q7.** In the runnable example, sampling with 10 steps recovers both modes, but sampling with 2 steps puts every sample near 0. What explains the failure with 2 steps?

- A. Two steps leave too much noise in the final samples to see the modes
- B. The noise schedule is undefined when fewer than ten steps are used
- C. With two steps the sampler visits only the negative noise levels of the schedule
- D. Each step must make a large, non-Gaussian change, so it gives the mean

??? success "Answer"
    **D.** With two steps, each step spans most of the noise range, and the denoiser's averaged
    prediction over such a large change is the mean between the modes.

    - A: The samples are concentrated near 0 with a spread of 0.02, so they are not noisy; they are
      averaged.
    - B: The sampler visits any subset of the schedule; the schedule is defined at every step.
    - C: Noise levels are not positive or negative; the sampler visits the highest and lowest levels.

**Q8.** What turns a diffusion model of video frames into a world model?

- A. Training it with more denoising steps, so that frames become sharper
- B. Training it on gameplay videos instead of general videos
- C. Conditioning the denoiser on past frames and the action taken
- D. Using a Transformer instead of a convolutional network as the denoiser

??? success "Answer"
    **C.** A world model predicts how the environment changes in response to an action. Giving the
    denoiser the history and the action makes its samples a prediction of the next frame under that
    action.

    - A: Sharper frames improve quality but do not make the model respond to actions.
    - B: Gameplay data alone gives a model of typical gameplay, not of the consequences of a chosen
      action.
    - D: The denoiser's architecture affects capacity and scaling, not whether actions are an input.

**Q9.** An agent trained inside a token-based world model of a shooting game never learns to dodge small projectiles two pixels wide, although it dodges large enemies. What is the most likely cause and fix?

- A. The reward head is inaccurate; train it with a two-hot target instead
- B. The imagination horizon is too short; imagine 50 steps instead of 15
- C. The actor is too small; double the size of its hidden layers
- D. The tokens drop the projectiles; model the frames in pixel space

??? success "Answer"
    **D.** A 16-token code of a whole frame can discard objects that small. If projectiles never
    appear in imagined frames, the agent cannot learn to avoid them; a pixel-space model keeps them.

    - A: A reward head error would affect all threats, not specifically the small ones.
    - B: Longer imagination does not help if the projectile is absent from every imagined frame.
    - C: The actor dodges large enemies, so its capacity is sufficient; it lacks the information.

**Q10.** An interactive diffusion world model must run at 20 frames per second, and each denoiser evaluation takes 10 ms. Which design choice makes this possible?

- A. Raise the number of denoising steps to 1,000 for much sharper frames
- B. Switch to an autoregressive model with 256 tokens in every frame
- C. Replace sampling with a single regression from noise to the frame
- D. Use a sampler and parameterisation that stay stable with few steps

??? success "Answer"
    **D.** At 20 frames per second each frame has 50 ms, which allows about five sequential
    evaluations. A sampler that works with a few steps fits the budget.

    - A: A thousand steps would take 10 seconds per frame.
    - B: 256 sequential evaluations would take 2.56 seconds per frame.
    - C: One regression fits the budget but produces the average of possible frames, which is blurred.

## Open source tools

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers): noise schedules, samplers and
  denoisers for experiments with diffusion models.
- [IRIS](https://github.com/eloialonso/iris): official code of the token-based agent world model.
- [DIAMOND](https://github.com/eloialonso/diamond): official code of the pixel-space diffusion world
  model, including playable Atari and *Counter-Strike: Global Offensive* models.

## Further reading

- [van den Oord, Vinyals and Kavukcuoglu (2017), *Neural Discrete Representation Learning*](https://arxiv.org/abs/1711.00937)
- [Ho, Jain and Abbeel (2020), *Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239)
- [Micheli, Alonso and Fleuret (2023), *Transformers are Sample-Efficient World Models*](https://arxiv.org/abs/2209.00588)
- [Alonso et al. (2024), *Diffusion for World Modeling: Visual Details Matter in Atari*](https://arxiv.org/abs/2405.12399)
