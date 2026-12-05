# Week 7: Prediction in Representation Space

## Learning objectives

By the end of this week, you should be able to:

- Contrast predicting pixels with predicting embeddings, and explain what each kind of model is
  forced to represent. *(understand)*
- Explain why a naive embedding-prediction loss collapses, and predict whether a given training
  variant will collapse. *(analyse)*
- Explain how the choice of masked regions decides whether masked prediction learns semantic or
  low-level features. *(understand, analyse)*
- Design a planner that reaches a goal image by searching over actions in embedding space, and
  identify the property of the encoder it relies on. *(apply, evaluate)*

## Scope and prerequisites

Weeks 2 to 6, in particular the target network idea of Week 5, CEM and MPC from Week 3, and
Transformers from Week 6. A **Vision Transformer** splits an image into patches (for example
\(16 \times 16\) pixels), embeds each patch as a token, and processes the tokens with a
Transformer; a video version uses small space-time blocks of a few frames.

## Before this week

??? question "In the consistency loss of Week 5, why is the target latent computed with a slowly updated copy of the encoder?"
    A target computed by the encoder being trained moves with every update, and the model can chase
    its own predictions. A slowly updated copy gives a stable target.

??? question "Why does a pixel-space generative world model need many network evaluations per frame (Week 6)?"
    It must produce every pixel: either one token at a time, or through many denoising steps over
    the whole image.

## Predicting pixels versus predicting embeddings

Film a tree in the wind and ask a model to predict the next second of video. The trunk and the
overall sway are predictable; the position of every leaf is not. A model trained to predict
**pixels** must account for all of that detail. Under a squared-error loss it predicts the average,
a blur over the leaves (Week 6); a generative model can sample one sharp guess, but spends much of
its capacity on texture that no decision depends on.

The alternative is to predict in a **representation space**. An encoder maps both the context and
the target to embeddings, and a predictor network is trained to predict the **embedding** of the
target from the embedding of the context. This design is called a **joint-embedding predictive
architecture**. It was proposed as a basis for world models in agents because the encoder is free to
discard detail that cannot be predicted and keep the structure that can.

![Left: a generative model predicts the target's pixels. Right: a joint-embedding model predicts the target's embedding, produced by a slowly updated target encoder.](assets/figures/w7-jepa.svg)

| | Predicting pixels | Predicting embeddings |
| --- | --- | --- |
| Predicts | the target's pixels or tokens | the target's embedding |
| Must model unpredictable detail | yes | no: the encoder can drop it |
| Can show what it predicts | yes | not directly; a separate decoder is needed |
| Main failure | wasted capacity, blur | collapse of the representation |

Week 5 made a related move: models that do not reconstruct observations, trained by reward, value
and consistency losses. Joint-embedding models go further and learn the representation from
**unlabelled video alone**, with no reward, and then reuse it for many tasks.

??? note "Source: the proposal"
    Y. LeCun, "A Path Towards Autonomous Machine Intelligence", position paper, 2022,
    [OpenReview](https://openreview.net/forum?id=BZ5a1r-kVsf).

## Collapse and asymmetric targets

Let \(e_\phi\) be the encoder, \(g_\theta\) the predictor, and \(x_c\), \(x_t\) a context and a target
(for example, two parts or two moments of the same video). The obvious loss is

\[
    \mathcal{L} = \bigl\lVert g_\theta\bigl(e_\phi(x_c)\bigr) - e_\phi(x_t) \bigr\rVert^2 .
\]

This loss has a trivial minimum: an encoder that maps **every** input to the same vector makes the
prediction exact and the loss zero, and the embedding carries no information. This is
**representation collapse**. It answers a common objection: predicting embeddings is not
"trivially easy" in a useful way, because the easy solution is useless, and the training method
must be designed so that it is not reached.

Two families of remedy are used.

1. **Asymmetric targets.** The target embedding is treated as a constant when differentiating
   (stop-gradient), and it is produced by a **target encoder** whose parameters \(\bar\phi\) are an
   exponential moving average (EMA) of the encoder's:
   \[
       \mathcal{L} = \bigl\lVert g_\theta\bigl(e_\phi(x_c)\bigr) - \operatorname{sg}\bigl(e_{\bar\phi}(x_t)\bigr) \bigr\rVert^2,
       \qquad \bar\phi \leftarrow \kappa\, \bar\phi + (1 - \kappa)\, \phi,
   \]
   with momentum \(\kappa\) typically between 0.99 and 0.9999. The encoder can no longer move the
   target towards its prediction; it can only make its prediction better. The predictor is part of
   the asymmetry: the two branches compute different functions. Collapse is not ruled out by a
   proof, but in practice this combination avoids it.
2. **Explicit regularisation.** Terms that require each embedding dimension to vary across a
   batch and different dimensions to be decorrelated, or contrastive losses that push the
   embeddings of different inputs apart.

!!! example "Worked example: how slowly does the target follow?"
    With \(\kappa = 0.99\), after the encoder's parameters change by \(\Delta\) and then stay fixed,
    the target has moved by \((1 - 0.99^k)\,\Delta\) after \(k\) updates: 63% of the change after 100
    updates and 99% after about 460. The target averages the encoder over roughly
    \(1 / (1 - \kappa) = 100\) recent updates. The same idea is the target network of value learning
    and the target encoder of Week 5's consistency loss.

??? note "Source: asymmetric targets and regularised embeddings"
    J.-B. Grill et al., "Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning",
    NeurIPS 2020, [arXiv:2006.07733](https://arxiv.org/abs/2006.07733) (stop-gradient, EMA target
    and predictor). A. Bardes, J. Ponce and Y. LeCun, "VICReg: Variance-Invariance-Covariance
    Regularization for Self-Supervised Learning", ICLR 2022,
    [arXiv:2105.04906](https://arxiv.org/abs/2105.04906).

## Masked prediction in embedding space

To learn from single images or videos, context and target are taken from **the same input**: some
regions are hidden, and the predictor must produce the target encoder's embeddings of the hidden
regions from the visible ones.

1. Split the input into patches (or space-time blocks for video). Choose the **target** regions and
   a **context** region that does not overlap them.
2. The encoder processes only the context patches.
3. The target encoder processes the full input; its outputs at the target positions are the
   prediction targets.
4. The predictor receives the context embeddings and a learnable "mask token" carrying the position
   of each target patch, and predicts the target embeddings.
5. The loss is the distance between predicted and target embeddings at the target positions.

The choice of regions decides what is learned. If the targets are small and scattered, each hidden
patch can be predicted from its immediate neighbours by interpolating texture, and the encoder
learns low-level features. If the targets are **large blocks**, the predictor must reason about what
objects are present and where they extend, and the encoder learns semantic features. For video,
the hidden regions extend **through time**; otherwise a hidden patch could be copied from the same
position in the adjacent frame.

A representation that encodes **motion** can be tested with a benchmark whose classes differ only in
how objects move, such as "pushing something from left to right" versus "from right to left". No
single frame distinguishes these classes, so a linear or small **probe** on a frozen encoder succeeds
only if the encoder represents the dynamics. Video models trained by masked prediction in embedding
space perform well on such benchmarks with the encoder frozen.

??? note "Source: masked prediction in embedding space"
    M. Assran et al., "Self-Supervised Learning from Images with a Joint-Embedding Predictive
    Architecture", CVPR 2023, [arXiv:2301.08243](https://arxiv.org/abs/2301.08243) (I-JEPA: large
    target blocks and an informative context matter; no hand-crafted augmentations; a ViT-H/14 trained
    on ImageNet in under 72 hours on 16 A100 GPUs). A. Bardes et al., "Revisiting Feature Prediction
    for Learning Visual Representations from Video", TMLR 2024,
    [arXiv:2404.08471](https://arxiv.org/abs/2404.08471) (V-JEPA: about 2 million public videos;
    frozen ViT-H/16 reaches 81.9% on Kinetics-400 and 72.2% on Something-Something v2 with an
    attentive probe).

## Planning towards a goal embedding

A representation that encodes dynamics is a basis for a world model. Keep the encoder **frozen**,
train a small **action-conditioned predictor** that maps the embeddings of recent frames and an
action to the embedding of the next frame, and plan in embedding space.

![The current frame and a goal image are encoded; candidate action sequences are rolled out by the predictor and scored by their distance to the goal embedding.](assets/figures/w7-plan.svg)

Given an image of the desired outcome:

1. Encode the current frame, \(z_t = e_\phi(o_t)\), and the goal image, \(z_g\).
2. Use CEM (Week 3) to search over action sequences \(a_{t:t+H-1}\). For each candidate, roll the
   predictor forward to obtain \(\hat z_{t+H}\).
3. Score each candidate by an **energy**, the distance to the goal:
   \(\mathcal{E}(a_{t:t+H-1}) = \lVert \hat z_{t+H} - z_g \rVert_1\).
4. Execute the first action of the best sequence and replan (MPC).

No reward is needed: the goal image defines the task, and the predictor can be trained on robot
videos with the commands that were sent, but no task labels or rewards. The method relies on one
property of the encoder: distances between embeddings must reflect how far apart situations are
**in the respects the task cares about**. If two arm positions that matter for the task map to
nearby embeddings, the energy cannot distinguish a plan that reaches the goal from one that does
not; if the embedding is sensitive to lighting, a plan can be penalised for a shadow.

!!! example "Worked example: the cost of one planning step"
    With CEM using 300 candidates, 10 iterations and a horizon of \(H = 5\), one replanning step
    needs \(300 \times 10 \times 5 = 15{,}000\) predictor evaluations (batched over candidates), but
    no decoding of images. If each batched predictor call over 300 candidates takes 20 ms, one
    planning step takes \(10 \times 5 \times 20 = 1{,}000\) ms: one second per action, which is
    acceptable for slow pick-and-place but not for fast control.

The approach has been demonstrated at two scales. A video encoder pretrained on over a million hours
of internet video, with an action-conditioned predictor post-trained on under 62 hours of unlabelled
robot video, performed pick-and-place from image goals on robot arms in two labs where no data had
been collected. A predictor trained on top of a frozen, general-purpose image encoder (patch
features from a self-supervised model) planned to goal observations in navigation, pushing and
particle-manipulation tasks.

??? note "Source: planning on frozen features"
    M. Assran et al., "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and
    Planning", 2025, [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) (V-JEPA 2-AC: predictor
    post-trained on under 62 hours of the DROID dataset; zero-shot deployment on Franka arms in two
    labs). G. Zhou, H. Pan, Y. LeCun and L. Pinto, "DINO-WM: World Models on Pre-trained Visual
    Features enable Zero-shot Planning", ICML 2025, [arXiv:2411.04983](https://arxiv.org/abs/2411.04983)
    (frozen DINOv2 patch features; six environments).

**What is given up.** An embedding-space world model cannot show what it predicts without a
separately trained decoder. For uses that need frames, such as a simulator that people watch or
play (Weeks 8 and 9), a generative model is still required.

## Runnable example: collapse and what the embedding keeps

The program below is runnable with NumPy alone: [week7_collapse.py](examples/week7_collapse.py).
Each observation mixes a predictable factor \(s\) (2 dimensions) with a nuisance (6 dimensions)
that has three times the standard deviation. Two views of the same moment share \(s\) but have
independent nuisances. A linear encoder and predictor are trained with and without stop-gradient
and EMA, and linear probes measure what the 2-dimensional embedding contains.

```python
--8<-- "week7_collapse.py"
```

Output:

```text
1. Training the encoder and predictor (spread = size of the embeddings)
  no stop-gradient
   step 0             spread  1.848   R^2 for s  0.05   R^2 for nuisance  0.32
   step 1000          spread  0.337   R^2 for s  1.00   R^2 for nuisance  0.00
   step 5000          spread  0.148   R^2 for s  0.97   R^2 for nuisance  0.00
   step 20000         spread  0.007   R^2 for s  0.16   R^2 for nuisance  0.00
  stop-gradient
   step 0             spread  1.852   R^2 for s  0.04   R^2 for nuisance  0.32
   step 1000          spread  0.755   R^2 for s  1.00   R^2 for nuisance  0.00
   step 5000          spread  0.782   R^2 for s  1.00   R^2 for nuisance  0.00
   step 20000         spread  0.777   R^2 for s  1.00   R^2 for nuisance  0.00
  stop-gradient+EMA
   step 0             spread  1.842   R^2 for s  0.05   R^2 for nuisance  0.32
   step 1000          spread  0.652   R^2 for s  1.00   R^2 for nuisance  0.00
   step 5000          spread  0.796   R^2 for s  1.00   R^2 for nuisance  0.00
   step 20000         spread  0.781   R^2 for s  1.00   R^2 for nuisance  0.00

2. PCA: the two directions of largest variance
   PCA                spread  4.350   R^2 for s  0.00   R^2 for nuisance  0.35
```

Three things to notice.

- **What is kept.** All three variants discard the nuisance within 1,000 steps and keep \(s\),
  because only \(s\) can be predicted from one view to the other. PCA, which keeps what a linear
  model reconstructing \(x\) would keep, captures the large nuisance and none of \(s\).
- **Collapse.** With gradients flowing into the target, the embeddings shrink steadily towards zero:
  the loss falls because both branches shrink, not because predictions improve. At step 5,000 a
  probe still recovers \(s\); by step 20,000 the embeddings are smaller than a little downstream noise
  and only 16% of the variance of \(s\) can be recovered.
- **The role of EMA.** In this small linear model the stop-gradient alone prevents collapse. In
  deep networks the EMA target also stabilises training; the example shows that it does not slow
  learning of what matters.

## Practice problems

??? question "Problem 1: a nuisance that can be predicted"
    Change `views()` so that the target view uses the **same** nuisance as the context view
    (`n_t = n_c`).

    1. Predict what the stop-gradient variant's 2-dimensional embedding will contain, and why.
    2. Run the program and compare.
    3. Relate the result to video: which parts of a scene can be predicted from one frame to the
       next, but are still irrelevant to a robot's task? What does this imply about relying on
       predictability alone to decide what an embedding keeps?

??? question "Problem 2: designing a goal-reaching planner"
    A robot must slide a block to a target position on a table, under lighting that changes during
    the day. You have a frozen video encoder pretrained on internet video and 40 hours of unlabelled
    videos of the robot pushing blocks, with the commands sent.

    1. Specify what the action-conditioned predictor takes as input and what it is trained to
       predict.
    2. Specify the energy used for planning and the planner. Estimate its cost per action with 200
       candidates, 8 iterations and \(H = 6\).
    3. Describe one test, before deployment, that checks whether embedding distances ignore lighting
       but reflect the block's position, and what you would change if the test fails.

## Summary

- Predicting pixels forces a model to account for unpredictable detail. Predicting embeddings lets
  the encoder keep what can be predicted and discard the rest, at the cost of not being able to show
  its predictions.
- A naive embedding-prediction loss is minimised by mapping every input to one vector. Stop-gradient,
  a slowly updated EMA target encoder and a predictor make the two branches asymmetric and avoid
  this collapse in practice; explicit variance and decorrelation terms are an alternative.
- In masked prediction, large target blocks (extended through time for video) force semantic
  features; small scattered targets can be filled in by interpolating texture.
- With a frozen encoder and an action-conditioned predictor, a planner can reach a goal image by
  minimising the distance between predicted and goal embeddings, without rewards. It works only if
  embedding distances reflect the task-relevant differences.

## Check your understanding

??? question "Why does an embedding-prediction loss without stop-gradient tend to collapse?"
    Mapping every input to the same vector makes the prediction exact and the loss zero, and
    gradients through the target branch can reach that solution by shrinking both branches.

??? question "Why must the hidden regions in video extend through time?"
    Otherwise a hidden patch could be predicted by copying the same position from an adjacent
    frame, which teaches nothing about objects or motion.

??? question "What does a planner in embedding space need instead of a reward function?"
    A goal, given as an image or observation, and an encoder whose embedding distances measure
    progress towards it.

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** A video model trained with squared error to predict the next frame of a tree in the wind produces a sharp trunk but blurred leaves. What explains the blur?

- A. The model has too few parameters to represent the shape of a leaf
- B. Leaf positions cannot be predicted, so the loss favours their average
- C. The training videos were recorded at a low resolution near the leaves
- D. Squared error ignores pixels that change between consecutive frames

??? success "Answer"
    **B.** The trunk's motion is predictable, so the model predicts it sharply. Each leaf's position
    is uncertain, and the prediction that minimises squared error is the average over the possible
    positions, which is a blur.

    - A: Model size does not remove uncertainty; a larger model trained with the same loss would
      still average over unpredictable positions.
    - C: Nothing suggests the leaves were recorded differently; the blur comes from the loss.
    - D: Squared error penalises changing pixels as much as static ones; it is the uncertainty that
      leads to averaging.

**Q2.** An encoder is trained so that a predictor maps the embedding of one video clip to the embedding of the next clip, with gradients flowing into both embeddings and no other terms. The loss falls to almost zero. What is the most likely outcome?

- A. The encoder has learned the dynamics of every scene in the training data
- B. The encoder has learned to keep only the predictable parts of each scene
- C. The encoder maps every clip to almost the same vector, which is useless
- D. The predictor has learned the identity map, so its embeddings are exact

??? success "Answer"
    **C.** Without stop-gradient or another safeguard, the loss is minimised by mapping every input
    to the same vector. A loss near zero is what collapse looks like; in the runnable example the
    embeddings shrink towards zero.

    - A: A near-zero loss would be expected from collapse as well; nothing distinguishes the two
      without a probe.
    - B: Keeping the predictable parts is what the asymmetric variants achieve; this variant has
      no protection against collapse.
    - D: An identity predictor gives zero loss only if consecutive embeddings are equal, which a
      collapsed encoder makes trivially true.

**Q3.** In the runnable example, PCA keeps the nuisance and none of \(s\), while the embedding-prediction encoders keep \(s\) and none of the nuisance. Why?

- A. Only \(s\) is shared by the two views, so only \(s\) can be predicted
- B. The nuisance is a non-linear function of \(x\), which PCA cannot capture
- C. The encoders were initialised close to the directions of \(s\)
- D. The nuisance has a lower variance than \(s\), so PCA keeps it

??? success "Answer"
    **A.** The target view's nuisance is independent of the context view's, so no encoder can
    predict it, and the loss is minimised by dropping it. PCA keeps the directions of largest
    variance, which belong to the nuisance.

    - B: The nuisance is mixed linearly into \(x\), and PCA captures it well (R² 0.35, the maximum
      for 2 of 6 dimensions).
    - C: At step 0 the encoders' probe R² for \(s\) is about 0.05; they learn the direction during
      training.
    - D: The nuisance has three times the standard deviation of \(s\), which is why PCA keeps it.

**Q4.** A target encoder is updated with momentum \(\kappa = 0.99\). The online encoder's weights change and then stay fixed. After about how many updates has the target moved 63% of the way?

- A. about 10 updates
- B. about 1 update
- C. about 1,000 updates
- D. about 100 updates

??? success "Answer"
    **D.** After \(k\) updates the target has moved \(1 - 0.99^k\) of the way, and \(0.99^{100} \approx e^{-1} \approx 0.37\).
    The time constant is \(1 / (1 - \kappa) = 100\).

    - A: After 10 updates the target has moved only about 10% of the way.
    - B: After one update it has moved 1%.
    - C: After 1,000 updates it has moved more than 99.99% of the way; this is the time constant for
      \(\kappa = 0.999\).

**Q5.** Two masked-prediction encoders are trained on images. One hides many small scattered patches; the other hides a few large blocks. Which one is likely to learn more semantic features, and why?

- A. The large blocks, because they cannot be filled in from neighbouring texture
- B. The small patches, because more patches give more prediction targets per image
- C. Both equally, because the same loss is minimised by the same features
- D. The small patches, because their positions are harder to predict than blocks

??? success "Answer"
    **A.** A small hidden patch can be predicted by interpolating its neighbours, which needs only
    low-level features. A large hidden block requires knowing what objects are present and how they
    extend.

    - B: More targets give more signal, but each target can be solved by interpolation.
    - C: The loss is the same in form, but the masking changes which features minimise it.
    - D: The positions of hidden patches are given to the predictor by the mask tokens; they are not
      predicted.

**Q6.** A frozen video encoder is evaluated with a small probe on a benchmark whose classes differ only in the direction in which an object is pushed. Why is this a useful test for a world model's encoder?

- A. It measures how well the encoder reconstructs the pixels of each frame
- B. It is the only benchmark on which encoders are trained by their authors
- C. No single frame shows the direction, so success requires encoding motion
- D. It requires the encoder to predict the reward of pushing in each direction

??? success "Answer"
    **C.** A single frame of an object being pushed left looks like one pushed right. A probe can
    separate the classes only if the frozen encoder represents how things move.

    - A: The probe classifies embeddings; it does not involve reconstructing pixels.
    - B: The benchmark is used for evaluation with a frozen encoder, not for training it.
    - D: The benchmark has class labels, not rewards.

**Q7.** A robot plans by minimising the distance between the predicted embedding and the embedding of a goal image. It reliably moves its arm to the right region, but fails to place the object in the correct one of two nearby slots. What is the most likely cause?

- A. The two slots have nearby embeddings, so the energy barely differs
- B. CEM uses too few candidates to find a plan that reaches either slot
- C. The planning horizon is too long for the arm to reach the target region
- D. The predictor was trained without rewards, so it cannot plan placement

??? success "Answer"
    **A.** Planning succeeds only to the extent that embedding distances reflect task-relevant
    differences. If the two slots look nearly the same to the encoder, the energy barely changes
    between them, and the planner has no signal to choose.

    - B: The planner reliably reaches the right region, so the search is finding good plans by the
      energy it is given.
    - C: The arm reaches the target region, so the horizon is sufficient.
    - D: Goal-image planning does not need rewards; the goal defines the task.

**Q8.** An action-conditioned predictor on a frozen encoder is trained on 60 hours of robot videos with the commands sent, but no task labels or rewards. How can the resulting model perform tasks it was never told about?

- A. The encoder was pretrained on videos of the same tasks with labels attached
- B. The predictor infers the reward of each task from the commands in the videos
- C. Each task is retrained with a few minutes of demonstrations before deployment
- D. A goal image defines each task; plans are scored by distance to it

??? success "Answer"
    **D.** The predictor learns how commands change the embedding. Any task that can be expressed as
    reaching a goal image can then be solved by planning towards that image's embedding.

    - A: The encoder was pretrained on unlabelled internet video, not on labelled robot tasks.
    - B: The videos contain no rewards to infer from, and the planner does not use rewards.
    - C: The deployment described was zero-shot, with no data from the new labs.

**Q9.** A planner's encoder has collapsed, mapping every image to almost the same vector. What happens when it plans towards a goal image?

- A. It reaches the goal quickly, because the predictor's error is near zero
- B. All plans have nearly equal energy, so none can be preferred
- C. It moves towards the image with the largest embedding, whatever the goal
- D. It refuses to plan, because the energy is undefined for collapsed vectors

??? success "Answer"
    **B.** If every image has nearly the same embedding, every predicted final embedding is close to
    the goal embedding, and the energy cannot distinguish good plans from bad ones.

    - A: A near-zero prediction error is exactly what collapse produces; it does not mean the
      predictions are informative.
    - C: All embeddings are nearly the same, so there is no image with a much larger embedding.
    - D: The energy is a distance and is always defined; it is simply nearly constant.

**Q10.** A team must build a world model of a game that people will play, seeing the predicted frames. Which kind of model should they choose?

- A. An embedding-prediction model, because it ignores unpredictable detail
- B. A generative model, because players must see frames that it can produce
- C. An embedding-prediction model, because planning in embeddings is cheaper
- D. A generative model, because embedding models cannot be action-conditioned

??? success "Answer"
    **B.** The product is the frames themselves. An embedding-prediction model cannot show what it
    predicts without a separately trained decoder.

    - A: Ignoring detail is a strength for planning, but players need to see the detail.
    - C: Cheaper planning does not help a product whose purpose is to show frames.
    - D: Embedding-space predictors can be action-conditioned, as in the planning section.

## Open source tools

- [V-JEPA 2](https://github.com/facebookresearch/vjepa2): official code and pretrained encoders and
  action-conditioned predictor, loadable through PyTorch Hub and Hugging Face `transformers`.
- [I-JEPA](https://github.com/facebookresearch/ijepa): official code for masked prediction on images.
- [DINO-WM](https://github.com/gaoyuezhou/dino_wm): official code for planning with a predictor on
  frozen self-supervised image features.

## Further reading

- [LeCun (2022), *A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf)
- [Grill et al. (2020), *Bootstrap Your Own Latent*](https://arxiv.org/abs/2006.07733)
- [Assran et al. (2023), *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*](https://arxiv.org/abs/2301.08243)
- [Bardes et al. (2024), *Revisiting Feature Prediction for Learning Visual Representations from Video*](https://arxiv.org/abs/2404.08471)
- [Assran et al. (2025), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*](https://arxiv.org/abs/2506.09985)
- [Zhou et al. (2024), *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*](https://arxiv.org/abs/2411.04983)
