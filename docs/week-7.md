# Week 7: Predicting in Representation Space: JEPA

## Learning objectives

By the end of this week, you should be able to:

- Contrast generative (pixel) prediction with joint-embedding prediction.
- Explain representation collapse and the stop-gradient and EMA remedy.
- Describe how a frozen encoder plus a learned latent predictor supports zero-shot planning.


## Scope and prerequisites

Weeks 2 and 6. Familiarity with Vision Transformers (ViTs) helps: a ViT splits an image into
patches (for example \(16 \times 16\) pixels), embeds each patch as a token, and processes the
tokens with a Transformer as in Week 6.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Why predict pixels at all? Generative versus joint-embedding prediction |
| 20 min | Collapse and how to avoid it: EMA targets and stop-gradients |
| 20 min | I-JEPA and V-JEPA: masked prediction in embedding space |
| 25 min | Planning on frozen features: V-JEPA 2-AC and DINO-WM |
| 10 min | Worked example: probing pretrained V-JEPA 2 features |


## Why predict pixels at all? Generative versus joint-embedding prediction

Imagine filming a tree in the wind and asking a model to predict the next second of video. The trunk
and the overall sway are predictable; the exact position of every leaf is not. A model trained to
predict **pixels** must model all of that unpredictable detail. Under a squared-error loss it
hedges by predicting a blurry average; a generative model (Week 6) can sample one sharp guess, but
only by spending enormous capacity on texture.

LeCun's 2022 position paper (Week 1) argues that intelligent agents should instead predict in an
**abstract representation space** that keeps the predictable, decision-relevant structure and
discards the rest. This is the **Joint-Embedding Predictive Architecture** (JEPA).

```text
 Generative (pixel) prediction             Joint-embedding prediction (JEPA)

   x_context ──► encoder ──► predictor       x_context ──► encoder f  ──► s_x ──► predictor g ──► ŝ_y
                               │                                                                  │  compare in
                               ▼                                                                  ▼  embedding space
                          predicted x_y      x_target  ──► encoder f̄ ──► s_y ─────────────────────┘
                               │
                          compare to x_y
                          in pixel space
```

| | Generative / reconstructive | Joint-embedding predictive |
| --- | --- | --- |
| Predicts | Pixels (or tokens) of the target | Embedding of the target |
| Must model unpredictable detail? | Yes | No: the target encoder can drop it |
| Can render what it predicts? | Yes | Not directly (needs a separate decoder) |
| Main risk | Wasted capacity, blur | Representation collapse |
| Examples | MAE, VQ-VAE + Transformer, diffusion | I-JEPA, V-JEPA, V-JEPA 2, DINO-WM |

Week 5 made a related move: MuZero and TD-MPC drop reconstruction and train latents with
consistency and value losses. JEPAs go further by learning the representation from **unlabelled
video alone**, with no reward, and then reusing it for many tasks.


## Collapse and how to avoid it: EMA targets and stop-gradients

If the loss is simply "predicted target embedding should equal actual target embedding", there is a
trivial solution: map every input to the same constant vector. Prediction is then perfect and the
representation is useless. This is **representation collapse**.

Self-supervised learning has found two main families of remedies.

1. **Architectural asymmetry (used by JEPAs).** The target embedding comes from a separate
   **target encoder** \(\bar f\) whose weights are an **exponential moving average** (EMA) of the
   context encoder \(f_\theta\), and the loss does not backpropagate into the target branch
   (stop-gradient):
   \[
       \bar\theta \leftarrow m\, \bar\theta + (1 - m)\, \theta, \qquad m \approx 0.996 \text{ to } 0.9999 .
   \]
   The target is a slowly moving, more stable version of the online encoder. Collapse is not
   strictly impossible, but in practice the combination of predictor, stop-gradient and EMA avoids
   it. (This trick originates in BYOL and is also used by DINO.)
2. **Explicit regularisation.** Add terms that force embeddings to have variance across a batch and
   decorrelated dimensions, as in VICReg, or use contrastive negatives, as in SimCLR.

!!! note "Connection to TD learning"
    The EMA target encoder plays the same role as the slowly updated **target network** in DQN and
    the target encoder used in TD-MPC's latent consistency loss (Week 5): a stable target avoids a
    model chasing its own moving predictions.


## I-JEPA and V-JEPA: masked prediction in embedding space

### I-JEPA

Assran et al.'s **I-JEPA** (2023) applies the idea to single images.

1. Split the image into patches. Choose several large **target blocks** and one large, spatially
   spread **context block** that does not overlap the targets.
2. The **context encoder** (a ViT) processes only the context patches.
3. The **target encoder** (EMA copy) processes the full image; its outputs at the target positions
   are the prediction targets.
4. A narrow **predictor** Transformer takes the context embeddings plus learnable mask tokens
   carrying the positions of a target block, and predicts the target embeddings.
5. The loss is the distance between predicted and target embeddings, averaged over target blocks.

The paper found two choices crucial: targets must be **large** enough to be semantic (so the
predictor must reason about objects, not textures), and the context must be **informative**. I-JEPA
uses no hand-crafted data augmentations, which earlier joint-embedding methods relied on, and it is
efficient: a ViT-Huge/14 was trained on ImageNet in under 72 hours on 16 A100 GPUs.

### V-JEPA

Bardes et al.'s **V-JEPA** (2024) extends the recipe to video. Video is tokenised into
spatio-temporal "tubelets" (for example \(2 \times 16 \times 16\): two frames by a \(16 \times 16\)
patch). Large regions are masked **across time**, and the predictor fills in their embeddings from
the visible context. Trained on about 2 million public videos with feature prediction as the only
objective, the largest model (ViT-H/16) reached 81.9% on Kinetics-400, 72.2% on
Something-Something v2 and 77.9% on ImageNet with a **frozen** backbone and a small attentive probe.

Something-Something v2 is worth noting: its classes ("pushing something from left to right") can
only be distinguished by **motion**, so good performance there suggests the representation encodes
dynamics, not just appearance.


## Planning on frozen features: V-JEPA 2-AC and DINO-WM

Representations that encode dynamics are a natural basis for a world model: keep the encoder
**frozen**, learn a small **action-conditioned predictor** on top, and plan in embedding space.

### V-JEPA 2 and V-JEPA 2-AC

**V-JEPA 2** (Assran et al., 2025) scales V-JEPA pretraining to over 1 million hours of internet
video plus images. The frozen encoder reaches 77.3% top-1 on Something-Something v2 and
state-of-the-art action anticipation on Epic-Kitchens-100, and, aligned with a language model,
strong video question answering.

**V-JEPA 2-AC** then post-trains an **action-conditioned predictor** with the encoder frozen, using
less than 62 hours of **unlabelled** robot video from the public DROID dataset (robot arm videos
with the arm's end-effector states and commands, but no task labels or rewards). The predictor is a
Transformer that takes the embeddings of past frames plus the robot's actions and predicts the
embedding of the next frame, trained with teacher-forcing and multi-step rollout losses.

**Planning with image goals.** Given an image of the desired outcome:

1. Encode the current frame and the goal image with the frozen encoder.
2. Use CEM (Week 3) to search over short action sequences; for each candidate, roll the predictor
   forward in embedding space.
3. Score each candidate by an **energy**: the distance between the predicted final embedding and
   the goal embedding.
4. Execute the first action and replan (MPC).

The model was deployed **zero-shot** on Franka robot arms in two different labs, performing
pick-and-place from image goals, with no data collected from those robots or labs and no reward or
task-specific training.

### DINO-WM

Zhou et al.'s **DINO-WM** (2024) asks whether a good off-the-shelf encoder is enough. It uses the
frozen spatial **patch features of DINOv2**, a self-supervised image encoder, as the state, and
trains a ViT predictor to predict the next patch features given the current features and action,
from offline trajectories. At test time it optimises action sequences so that predicted features
reach a goal observation's features, as above. Because goals are just target observations, one
model serves many tasks without rewards, expert demonstrations or inverse models. It was evaluated
on six environments spanning maze navigation, pushing objects of varied shapes, and multi-particle
manipulation.

!!! tip "Why does planning in embedding space work?"
    The distance between embeddings is a meaningful measure of "how far from the goal" only if the
    encoder places similar situations close together and different ones far apart. Pretraining on
    huge amounts of video, or using strong self-supervised features, is what makes that distance
    meaningful without any reward signal.


## Worked example: probing pretrained V-JEPA 2 features

A **probe** tests what a frozen representation contains by training a small classifier on top of
it. The worked example below loads a pretrained encoder and shows the pattern.

1. Load the encoder and its preprocessor through PyTorch Hub.
2. Extract features for short clips from two classes that differ only in motion (for example,
   "pushing left" versus "pushing right" from Something-Something v2, or clips you record yourself).
3. Average-pool the patch tokens and fit a logistic-regression probe.

If the probe separates the classes well, the representation encodes direction of motion. Running the
same probe on a frame-level image encoder (for example DINOv2 on the middle frame) gives a useful
comparison: an image encoder cannot tell left from right motion in a single frame.


## Key equation

A JEPA predicts the target embedding from the context embedding:

\[
    \mathcal{L} = \left\| g_\phi\!\left(f_\theta(\mathbf{x}_{\text{context}}), \mathbf{m}\right)
      - \operatorname{sg}\!\left[\bar f(\mathbf{x}_{\text{target}})\right] \right\|_1,
\]

where \(\bar f\) is an exponential moving average of \(f_\theta\) and \(\operatorname{sg}\) stops gradients.

Planning toward a goal image \(x_g\) minimises an energy in embedding space:

\[
    a^*_{t:t+H} = \arg\min_{a_{t:t+H}} \left\| \hat s_{t+H}(a_{t:t+H}) - f(x_g) \right\|_1 .
\]


## Code sketch

```python
import torch

# Load a pretrained V-JEPA 2 encoder via torch.hub (see the repo README for model names)
processor = torch.hub.load("facebookresearch/vjepa2", "vjepa2_preprocessor")
encoder = torch.hub.load("facebookresearch/vjepa2", "vjepa2_vit_large")

# The action-conditioned world model (large download; GPU recommended)
# encoder_ac, predictor_ac = torch.hub.load("facebookresearch/vjepa2", "vjepa2_ac_vit_giant")
```

The JEPA training step, in outline:

```python
ctx_idx, tgt_idx = sample_masks(num_patches)              # large target blocks, informative context
with torch.no_grad():
    targets = target_encoder(video)[:, tgt_idx]           # EMA encoder, no gradient
pred = predictor(context_encoder(video, keep=ctx_idx), positions=tgt_idx)
loss = (pred - targets).abs().mean()
loss.backward(); opt.step()
for p, tp in zip(context_encoder.parameters(), target_encoder.parameters()):
    tp.data.mul_(m).add_((1 - m) * p.data)                # EMA update
```


## Open source tools

- [V-JEPA 2](https://github.com/facebookresearch/vjepa2): official code; checkpoints also on Hugging Face `transformers`.
- [DINO-WM](https://github.com/gaoyuezhou/dino_wm): official code.


## Summary

- Pixel prediction wastes capacity on unpredictable detail. JEPAs predict the **embedding** of a
  target from the embedding of a context, so the target encoder can ignore what cannot be predicted.
- Embedding prediction risks **collapse** to a constant. An EMA target encoder with stop-gradient
  (or variance and covariance regularisation) prevents it.
- I-JEPA predicts large masked image blocks; V-JEPA predicts masked spatio-temporal regions of video,
  learning motion-sensitive features from about 2 million videos.
- V-JEPA 2 scales pretraining to over a million hours of video; V-JEPA 2-AC adds an action-conditioned
  predictor trained on under 62 hours of robot video and plans with CEM towards image goals,
  zero-shot on real robot arms.
- DINO-WM shows that frozen self-supervised image features plus a learned predictor already support
  goal-conditioned planning across several tasks.


## Check your understanding

??? question "What is representation collapse, and why is it a risk in JEPA training?"
    The encoder could map every input to the same vector, making prediction trivially perfect. EMA targets and stop-gradients prevent this.

??? question "Why might predicting in representation space be easier than predicting pixels?"
    Many pixel details (leaf textures, sensor noise) are unpredictable and irrelevant; an embedding can discard them and keep what is predictable.

??? question "Why does V-JEPA 2-AC need no reward function to pick up an object?"
    The task is specified by a goal image. The planner minimises the distance between predicted and goal embeddings, which acts as the cost.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** What is the key difference between a JEPA and a generative model such as a masked autoencoder?

- A. A JEPA uses no neural networks
- B. A JEPA needs labelled data
- C. A JEPA predicts the embedding of the target rather than its pixels
- D. A JEPA can only process text

??? success "Answer"
    **C.** The loss is computed in representation space. JEPAs are self-supervised (B) and work on
    images and video (D).

**Q2.** A model is trained to predict the next video frame of a tree in the wind with a squared-error pixel loss. Its predictions of the leaves are blurry. Why?

- A. Leaf positions are unpredictable, and under squared error the optimal prediction is the average over possible outcomes
- B. The model has too many parameters
- C. Squared error cannot be minimised by gradient descent
- D. Video frames are always blurry

??? success "Answer"
    **A.** Squared error is minimised by the conditional mean, which blurs over the many possible
    leaf configurations. This motivates either generative sampling or predicting in an embedding
    space that ignores such detail.

**Q3.** What is representation collapse?

- A. The predictor becomes too large to train
- B. The encoder maps every input to (nearly) the same embedding, making the prediction loss trivially small
- C. The target blocks overlap the context block
- D. The model forgets earlier training data

??? success "Answer"
    **B.** A constant embedding is perfectly predictable but useless.

**Q4.** In I-JEPA and V-JEPA, how are the target encoder's weights obtained?

- A. As an exponential moving average of the context encoder's weights, with no gradient flowing into the target branch
- B. By training the target encoder with its own separate labelled dataset
- C. By copying the predictor's weights
- D. They are fixed at random initialisation forever

??? success "Answer"
    **A.** The EMA target plus stop-gradient provides a stable, slowly improving target and is the
    main defence against collapse.

**Q5.** I-JEPA found that target blocks should be fairly large. What is the reason?

- A. Large blocks are cheaper to encode
- B. Small blocks cause collapse
- C. Large blocks remove the need for a predictor
- D. Large targets force the model to predict semantic content (objects and parts) rather than low-level texture

??? success "Answer"
    **D.** Predicting a small patch can be solved from local texture; predicting a large region
    requires understanding what is in the image.

**Q6.** Why is strong performance on Something-Something v2 particularly informative about a video representation?

- A. Its classes can only be distinguished by motion, so the representation must encode dynamics, not just appearance
- B. It is the largest video dataset
- C. It contains only robot videos
- D. It measures image classification accuracy

??? success "Answer"
    **A.** Labels such as "pushing something left to right" depend on how things move. A single
    frame is often insufficient.

**Q7.** What does V-JEPA 2-AC add to the pretrained V-JEPA 2 encoder?

- A. A pixel decoder trained on internet video
- B. A reward model trained on human labels
- C. An action-conditioned predictor, trained on less than 62 hours of unlabelled robot video with the encoder frozen
- D. A language model that writes robot code

??? success "Answer"
    **C.** The encoder stays frozen; only the action-conditioned predictor is learned from DROID
    robot video. No rewards or labels are used (B).

**Q8.** How does V-JEPA 2-AC choose actions to reach a goal image?

- A. It imitates human demonstrations of the task
- B. It searches over action sequences with CEM, scoring each by the distance between the predicted embedding and the goal image's embedding, and replans after each step
- C. It uses MCTS over discrete actions
- D. It trains a policy with PPO in the real lab

??? success "Answer"
    **B.** Planning is MPC with CEM in embedding space; the energy is distance to the goal
    embedding. No demonstrations (A) or real-world RL (D) are used.

**Q9.** What does DINO-WM use as its state representation?

- A. Raw pixels
- B. Discrete tokens from a VQ-VAE
- C. Joint angles only
- D. Frozen patch features from the pretrained DINOv2 image encoder

??? success "Answer"
    **D.** DINO-WM keeps DINOv2 frozen and learns only a predictor of future patch features given
    actions.

**Q10.** A JEPA world model plans successfully towards goal images but cannot show you a picture of its predicted future. Why?

- A. It predicts embeddings, not pixels; producing images would require a separately trained decoder
- B. Its predictions are always wrong
- C. It has no encoder
- D. It only works on text

??? success "Answer"
    **A.** This is a genuine trade-off of joint-embedding prediction: it gains efficiency and
    robustness to irrelevant detail but gives up direct rendering, which matters for uses such as
    human-facing simulators (Weeks 8–10).


## Further reading

- [Assran et al. (2023), *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA)](https://arxiv.org/abs/2301.08243)
- [Bardes et al. (2024), *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA)](https://arxiv.org/abs/2404.08471)
- [Assran et al. (2025), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985)
- [Zhou et al. (2024), *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*](https://arxiv.org/abs/2411.04983)
