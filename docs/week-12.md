# Week 12: Do World Models Understand the World? Evaluation and Open Problems

## Learning objectives

By the end of this week, you should be able to:

- Distinguish in-distribution, out-of-distribution and combinatorial generalisation for world models.
- Critically evaluate claims that a model "understands physics".
- Explain how an LLM can serve as a world model inside a planner, using MCTS over reasoning steps.


## Scope and prerequisites

All previous weeks. This lecture is more discursive than earlier ones: it asks how we would **know**
whether the models of Weeks 1–11 have learned how the world works, and closes the course with a map
of the field.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | Generalisation: in-distribution, out-of-distribution, combinatorial |
| 20 min | Physics benchmarks: PhyWorld and Physics-IQ |
| 20 min | Language models as world models: Reasoning via Planning (RAP) |
| 15 min | Open problems: long-horizon consistency, causality, compute, safety |
| 15 min | Course wrap-up: a taxonomy of world models |


## Generalisation: in-distribution, out-of-distribution, combinatorial

"Understanding" is a slippery word. A useful operational version is: **does the model make correct
predictions in situations it was not trained on, in the way that knowing the underlying rules would
allow?** Three kinds of test situation are worth distinguishing.

| Test type | Definition | Physics example |
| --- | --- | --- |
| **In-distribution (ID)** | New samples from the same distribution as training | A ball with a speed inside the training range |
| **Out-of-distribution (OOD)** | Values or conditions outside the training range | A ball faster than any seen in training |
| **Combinatorial** | Familiar components in new combinations | Object shapes and motions each seen before, but never together |

A model that has learned Newton's laws should handle all three. A model that has memorised and
interpolates training cases will do well in distribution, partly in combination, and fail out of
distribution.

### How to measure

- **Pixel and perceptual metrics** (PSNR, LPIPS): compare generated frames with ground truth frame by
  frame. Sensitive to small misalignments; uninformative when several futures are plausible.
- **Distribution metrics** (FID for images, FVD for video): compare statistics of features of real and
  generated samples with the Fréchet distance (see the key equation). They measure **realism**, not
  correctness: a physically wrong but realistic-looking video can score well.
- **Physical quantity checks**: extract positions or velocities from the generated video and compare
  them with what physics predicts. This needs controlled scenes, as in the benchmarks below.
- **Downstream usefulness**: train or evaluate a policy with the model and measure real return. This
  is the test that the agent world models of Weeks 3–5 are judged by.


## Physics benchmarks: PhyWorld and Physics-IQ

### PhyWorld: a controlled experiment

Kang et al.'s *How Far is Video Generation from World Model: A Physical Law Perspective* (2024) built
a 2D simulator of simple objects moving and colliding under classical mechanics (uniform motion,
elastic collisions, parabolic motion). Because the simulator gives unlimited data and exact ground
truth, they could train diffusion video models of increasing size on increasing amounts of data and
check whether generated motion obeys the laws.

Findings:

- **In distribution**: near-perfect generalisation, improving with scale.
- **Combinatorial**: measurable improvement that follows a scaling trend as data and model grow.
- **Out of distribution**: failure, and scaling did not fix it.

Probing how the models generalise, the authors found **case-based** behaviour: rather than applying a
general rule, the model reproduces the most similar training example. When matching a new situation
to training cases, the models prioritised attributes in the order **colour > size > velocity >
shape**. In other words, a model might decide how an object moves by its colour, which no physical
law supports. Their conclusion is that scaling alone appears insufficient for video models to
discover fundamental physical laws.

### Physics-IQ: real-world physical understanding

Motamed et al.'s **Physics-IQ** (2025) tests large video models on **real** videos of physical
events covering solid mechanics, fluid dynamics, optics, thermodynamics and magnetism. Each test gives
the model the beginning of a real video and asks it to continue; the continuation is compared with
what actually happened, using metrics of **where**, **when** and **how much** motion occurs. Because
real physical processes vary from take to take, the benchmark also measures how much two real
recordings of the same event differ, which gives a ceiling for what is achievable.

Findings across models including Sora, Runway, Pika, Lumiere, Stable Video Diffusion and VideoPoet:

- Physical understanding is **severely limited** across current models.
- Physical understanding is **uncorrelated with visual realism**: the most realistic-looking models are
  not the most physically accurate.
- Some cases are solved, suggesting that some physical principles may be learnable from observation
  alone.

!!! tip "How to read a claim that a model understands physics"
    Ask: (1) Was it tested **out of distribution** or only on typical cases? (2) Was correctness
    measured against **ground truth**, or was realism judged by eye or by FVD? (3) Is there a
    **counterfactual** test, where changing the cause changes the effect correctly? (4) Are the
    examples **cherry-picked** demos or a systematic benchmark?


## Language models as world models: Reasoning via Planning (RAP)

The term "world model" is also used for language models. Two questions arise: do LLMs contain world
models, and can an LLM **be used** as a world model for planning?

### Do sequence models learn world models?

Li et al.'s *Emergent World Representations* (2022) trained a GPT-style model only to predict legal
next moves in the board game Othello, never showing it the board. Probes found an internal
representation of the **board state**, and **intervening** on that representation changed the model's
predictions in the way a changed board would. This is evidence that predicting sequences can produce
an internal state that tracks the hidden world, at least in a small, closed domain.

### RAP: an LLM as both world model and agent

Hao et al.'s **Reasoning via Planning** (RAP, 2023) argues that LLMs struggle with multi-step planning
partly because chain-of-thought reasoning has no explicit **world model**: it never predicts the state
that results from a step, and never explores alternatives. RAP repurposes the same LLM in two roles:

- **Agent**: propose candidate next actions or reasoning steps.
- **World model**: predict the **next state** after a step (for example the configuration of blocks
  after "pick up the red block", or the values of intermediate variables in a maths problem).

It then runs **MCTS** (Week 5) over this tree of states, with task-specific rewards (for example the
LLM's own confidence or whether a sub-goal is reached) guiding the search towards high-reward
reasoning paths.

```text
 state s_0 (problem) ──LLM-as-agent──► candidate steps a_1, a_2, a_3
       │                                      │
       └──────── LLM-as-world-model ──────────► predicted next states s_1, s_2, s_3
                                                    │
                        MCTS: select, expand, simulate, back up rewards ──► best reasoning path
```

RAP outperformed chain-of-thought and least-to-most prompting with self-consistency on plan
generation (Blocksworld), maths reasoning and logical inference. In plan generation, RAP with
LLaMA-33B achieved a 33% relative improvement over GPT-4 with chain-of-thought.

The connection to the rest of the course is direct: this is MuZero's recipe (learned model + search
+ value) with a language model supplying both the model and the policy prior.


## Open problems: long-horizon consistency, causality, compute, safety

1. **Long-horizon consistency and memory.** Generative world models keep a finite context and forget
   what left it (Week 9). Agent world models suffer compounding error (Weeks 1 and 3). How to keep a
   persistent, consistent world state over hours rather than seconds is open: explicit 3D or object
   memory, retrieval, and state-space sequence models are all being explored.
2. **Causality and counterfactuals.** A world model must predict the effect of **interventions**, not
   just correlations in passive video. Most video data is observational; deciding what would have
   happened under a different action requires models that separate cause from coincidence.
3. **Physical correctness versus plausibility.** Training objectives reward realism; benchmarks such as
   PhyWorld and Physics-IQ show that realism does not imply correct physics. Combining learned models
   with physical structure (simulators, conservation laws, 3D representations) is an active
   direction.
4. **Abstraction level.** Pixels (Weeks 8–10), latents (Weeks 2–4), value-equivalent states (Week 5) or
   embeddings (Week 7)? The right level likely depends on the use, and hierarchical models that
   predict at several levels of abstraction are largely unsolved.
5. **Compute and efficiency.** Video world models need thousands of GPUs to train and large GPUs to run
   in real time. Planning with them, which needs many imagined rollouts per decision, multiplies the
   cost.
6. **Evaluation.** We lack agreed benchmarks that measure what matters for decisions: action
   following, counterfactual correctness and downstream utility.
7. **Safety and misuse.** Policies trained in learned simulators may exploit model errors (Weeks 1, 3,
   11). Photorealistic generative models raise misuse concerns that require guardrails (Week 10).


## Course wrap-up: a taxonomy of world models

Every world model in the course answers four questions. The table summarises the main systems.

| System (week) | State | Predicts | Generator | Used for |
| --- | --- | --- | --- | --- |
| V-M-C World Models (1) | VAE latent | Next latent (mixture) | MDN-RNN | Training a small controller, also in the "dream" |
| PlaNet (2) | RSSM latent | Next latent, reward, frame | Recurrent stochastic model | Planning with CEM |
| PETS, MBPO (3) | Low-dimensional state | Next state distribution | Probabilistic ensemble | MPC; short synthetic rollouts for SAC |
| Dreamer V1–V3 (4) | RSSM latent | Next latent, reward, continue, frame | RSSM | Actor-critic in imagination |
| MuZero, EfficientZero (5) | Hidden state (no decoder) | Reward, value, policy | Learned dynamics | MCTS |
| TD-MPC2 (5) | Latent (no decoder) | Next latent, reward, value | MLP dynamics | MPPI planning |
| IRIS, DIAMOND (6) | Tokens; pixels | Next frame, reward | Transformer; diffusion | Actor-critic in imagination |
| I-JEPA, V-JEPA 2-AC, DINO-WM (7) | Embedding | Future embedding | Transformer predictor | Representation learning; CEM to goal images |
| UniSim, UniPi, NWM (8) | Video latents | Future video | Video diffusion | Simulator; video planning; trajectory ranking |
| Genie, GameNGen, Oasis (9) | Tokens; latents | Next frame | MaskGIT; diffusion | Playable environments |
| Cosmos (10) | Video latents or tokens | Future video | Diffusion; autoregressive | Pretrain then post-train for embodiments |
| DayDreamer, GAIA-1, Vista (11) | Latents; tokens | Next latent; future video | RSSM; Transformer; diffusion | Real-robot learning; driving simulation |
| RAP (12) | Text | Next state in text | LLM | MCTS over reasoning steps |

The four recurring questions from Week 1:

- **What is the state?** From compact latents to tokens, pixels and embeddings.
- **What is predicted?** Everything (reconstruction), only what decisions need (value equivalence), or
  abstract features (JEPA).
- **How is it used?** Search (MCTS, CEM, MPPI), amortised policies trained in imagination, or simulation
  for people and other systems.
- **How do we know it is right?** Downstream return, prediction error, realism, and, increasingly,
  targeted tests of physical and causal understanding.


## Key equation

The Fréchet distance between Gaussian fits of real and generated feature statistics is

\[
    d^2 = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|^2
      + \operatorname{tr}\!\left(\Sigma_r + \Sigma_g - 2\,(\Sigma_r \Sigma_g)^{1/2}\right),
\]

used by FID for images and FVD for video. It measures visual realism, not physical correctness.


## Code sketch

```python
# Template: evaluate a world model by downstream return, not only by pixels
def evaluate_in_real_env(policy, env, episodes=10):
    returns = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done, total = False, 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(policy(obs))
            total += r
            done = term or trunc
        returns.append(total)
    return sum(returns) / len(returns)
```

A PhyWorld-style check of a generated video, in outline:

```python
# Track the ball's centre in each generated frame, then fit a line: uniform motion should be linear.
positions = [ball_centre(frame) for frame in generated_frames]       # e.g. colour thresholding
velocity, intercept = np.polyfit(np.arange(len(positions)), positions, 1)
error = abs(velocity - true_velocity) / abs(true_velocity)
```


## Open source tools

- [PhyWorld](https://phyworld.github.io): project page for physical-law generalisation tests.
- [Physics-IQ benchmark](https://arxiv.org/abs/2501.09038): code linked from the paper, to evaluate an open video model.


## Summary

- Judge world models by generalisation: in-distribution, out-of-distribution and combinatorial.
  Understanding the rules should give all three.
- Realism metrics such as FID and FVD do not measure physical correctness.
- PhyWorld shows video diffusion models generalise in distribution, partly combinatorially, and fail
  out of distribution, behaving case-based and prioritising colour over shape. Physics-IQ shows current
  large video models have limited physical understanding, uncorrelated with visual realism.
- Sequence models can develop internal world states (Othello-GPT). RAP uses an LLM as both world model
  and agent and searches over reasoning steps with MCTS.
- Open problems include long-horizon memory, causality, physical correctness, the right level of
  abstraction, compute, evaluation and safety.
- All world models in the course differ in the state they use, what they predict, how they generate and
  how they are used.


## Check your understanding

??? question "Why can a model with excellent FVD still fail a physics test?"
    FVD compares feature statistics of real and generated videos. A video can look realistic while violating physical laws, and FVD does not check ground-truth trajectories.

??? question "What is case-based generalisation, and why is it not the same as learning a law?"
    The model predicts by reproducing the most similar training example rather than applying a general rule. It works near the training data but fails when no similar case exists.

??? question "In RAP, which roles does the LLM play?"
    It proposes candidate steps (agent) and predicts the resulting state after each step (world model); MCTS combines them to search for a high-reward reasoning path.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** A video model trained on balls moving at speeds between 1 and 4 units per second is tested on a ball moving at 8 units per second. This is a test of:

- A. In-distribution generalisation
- B. Out-of-distribution generalisation
- C. Combinatorial generalisation
- D. Reconstruction error

??? success "Answer"
    **B.** The speed is outside the training range. Combinatorial tests (C) recombine values that
    were each seen in training.

**Q2.** What does FVD primarily measure?

- A. Whether generated videos obey physical laws
- B. The number of frames per second
- C. How similar the distribution of features of generated videos is to that of real videos
- D. The accuracy of action following

??? success "Answer"
    **C.** FVD is a Fréchet distance between feature statistics: a realism measure, not a physics or
    controllability measure.

**Q3.** In the PhyWorld study, how did video diffusion models perform out of distribution, and did scaling help?

- A. They failed, and scaling data and model size did not fix it
- B. They succeeded perfectly once scaled
- C. They performed equally in and out of distribution
- D. They were not tested out of distribution

??? success "Answer"
    **A.** In-distribution performance was near perfect and combinatorial generalisation improved with
    scale, but out-of-distribution generalisation failed.

**Q4.** PhyWorld found that models prioritise attributes in the order colour > size > velocity > shape when matching to training cases. What does this suggest?

- A. Colour is a fundamental physical quantity
- B. The models apply Newton's laws exactly
- C. Shape is the most important cue for physics
- D. The models generalise by similarity to training examples rather than by learning the physical laws, since colour should not determine motion

??? success "Answer"
    **D.** Relying on a physically irrelevant cue such as colour is a hallmark of case-based
    matching.

**Q5.** What is a key finding of Physics-IQ about current video generation models?

- A. Their physical understanding is severely limited and is not correlated with how visually realistic they are
- B. The most realistic models are always the most physically accurate
- C. They all achieve the physical-variance ceiling
- D. They can only generate fluids

??? success "Answer"
    **A.** Visual realism does not imply physical understanding.

**Q6.** Why does Physics-IQ measure how much two real recordings of the same physical event differ?

- A. To compress the dataset
- B. To provide a realistic upper bound, since even reality varies between takes and no model can be expected to match one recording exactly
- C. To train the models
- D. To compute FID

??? success "Answer"
    **B.** Physical variance between real takes sets the ceiling for any prediction.

**Q7.** What did the Othello-GPT study (Li et al., 2022) find?

- A. The model memorised every game and had no internal state
- B. The model learned the rules from a written description
- C. A model trained only to predict legal moves developed an internal representation of the board that could be intervened on to change its predictions
- D. The model could not predict legal moves

??? success "Answer"
    **C.** Probing and interventions showed an emergent board-state representation.

**Q8.** In RAP, what does the LLM do in its "world model" role?

- A. It predicts the state that results from taking a reasoning step or action
- B. It chooses the final answer without search
- C. It computes FID
- D. It replaces the MCTS algorithm

??? success "Answer"
    **A.** The world model role predicts next states; the agent role proposes steps; MCTS searches
    over both.

**Q9.** Which earlier system's recipe does RAP most closely resemble?

- A. The VAE of Week 2
- B. MuZero (Week 5): a learned model plus a policy prior, combined by tree search guided by rewards and values
- C. DDPM (Week 6)
- D. V-JEPA (Week 7)

??? success "Answer"
    **B.** RAP is model + search + reward, with an LLM supplying the model and the policy prior.

**Q10.** A company releases a video model and says it "understands physics", showing ten impressive demo videos. Which follow-up would provide the strongest evidence for or against the claim?

- A. More demo videos at higher resolution
- B. A lower FVD score
- C. A larger parameter count
- D. A systematic benchmark comparing generated outcomes with ground truth, including out-of-distribution and counterfactual cases

??? success "Answer"
    **D.** Cherry-picked demos, realism metrics and scale do not test understanding. Ground-truth,
    out-of-distribution and counterfactual tests do.


## Further reading

- [Kang et al. (2024), *How Far is Video Generation from World Model: A Physical Law Perspective*](https://arxiv.org/abs/2411.02385)
- [Motamed et al. (2025), *Do generative video models understand physical principles?* (Physics-IQ)](https://arxiv.org/abs/2501.09038)
- [Hao et al. (2023), *Reasoning with Language Model is Planning with World Model* (RAP)](https://arxiv.org/abs/2305.14992)
- [Li et al. (2022), *Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task*](https://arxiv.org/abs/2210.13382)
