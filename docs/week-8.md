# Week 8: Video Generation as World Simulation

## Learning objectives

By the end of this week, you should be able to:

- Explain how conditioning a video model on actions or language turns it into a simulator.
- Describe the "plan as video, then inverse dynamics" recipe.
- Identify failure modes: hallucinated objects, inconsistency over long horizons and physics violations.


## Scope and prerequisites

Week 6 (diffusion, tokenizers, Transformers) and Week 3 (MPC). This week moves from world models
trained for one agent in one game to **general-purpose video models** trained on large, diverse
video collections.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 20 min | From video models to simulators: action and language conditioning |
| 20 min | UniSim: a learned interactive real-world simulator |
| 20 min | UniPi: plan as video, then inverse dynamics |
| 15 min | Navigation World Models |
| 15 min | Failure modes and demo with an open video diffusion model |


## From video models to simulators: action and language conditioning

Modern text-to-video models produce strikingly realistic clips. OpenAI's 2024 technical report on
Sora, *Video generation models as world simulators*, argued that scaling video generation is a
promising path towards general-purpose simulators of the physical world, pointing to emergent 3D
consistency and object permanence in its samples. That is a claim to examine, not assume, and
Week 12 returns to it with evidence.

### What turns a video model into a world model?

Recall the Week 1 definition: a world model predicts how the world changes **in response to
actions**. A video model \(p(\mathbf{x}_{t+1:t+H} \mid \mathbf{x}_{1:t})\) that just continues a clip
is a model of *passive* dynamics. It becomes a world model when it is **conditioned on an action or
intervention** \(\mathbf{c}\):

\[
    p_\theta(\mathbf{x}_{t+1:t+H} \mid \mathbf{x}_{1:t}, \mathbf{c}).
\]

The "action" can take several forms:

| Conditioning | Example | Who can use it |
| --- | --- | --- |
| Low-level control | Robot end-effector deltas, steering and throttle, camera motion | Controllers, RL agents |
| Language instruction | "open the drawer", "pick up the red block" | High-level planners, people |
| Goal image | A picture of the desired outcome | Goal-conditioned planners |

The key test is **counterfactual**: given the same history, different actions should produce
correspondingly different futures. A model that ignores the action and generates a plausible-looking
continuation is a video model, not a world model.

### How conditioning is implemented

In a diffusion model (Week 6) the denoiser receives the conditioning as extra input: past frames are
concatenated as context (or encoded as tokens), actions and text are embedded and injected through
cross-attention or adaptive normalisation layers. Most large models operate in the latent space of a
**video tokenizer** (latent diffusion), which compresses space and time so that generation is
affordable. **Classifier-free guidance** is commonly used to strengthen conditioning: train with the
condition randomly dropped, then at sampling time extrapolate
\(\hat\epsilon = \epsilon_\theta(x_t, \varnothing) + w\,[\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing)]\)
with guidance weight \(w > 1\).

### How a video world model can be used

1. **As a simulator for training policies** (UniSim): run RL or train vision-language policies on
   generated experience.
2. **As a planner** (UniPi): generate a video of the task being done, then extract actions.
3. **As a scorer of candidate plans** (Navigation World Models): imagine the outcome of candidate
   action sequences and pick the best, as in MPC.


## UniSim: a learned interactive real-world simulator

Yang et al.'s **UniSim** (2023) set out to learn a universal simulator of real-world interaction.
Its central insight concerns **data**: no single dataset covers everything, but different datasets
cover different axes of experience.

- Image and video datasets with rich **objects and scenes**.
- Robotics data with densely sampled **low-level actions**.
- Navigation data with diverse **movement**.
- Videos with **language** descriptions of what happens.

UniSim unifies all of these as "observation, action, next observation" by treating text
descriptions, motor commands and camera motions as different kinds of action input, and trains a
single video diffusion model conditioned on past frames and the action. The result can simulate
both high-level instructions ("open the drawer") and low-level controls from otherwise static scenes.

The paper then **trains policies purely in the simulator**:

- a high-level vision-language planner for long-horizon manipulation, and
- a low-level RL policy,

and reports that both transfer **zero-shot** to the real world. It also shows that video captioning
models improve when trained with simulated experience. This is the Dyna idea of Week 1 at internet
scale: real data trains the model, the model trains the policy.


## UniPi: plan as video, then inverse dynamics

Du et al.'s **UniPi** (2023) casts decision-making itself as **text-conditioned video generation**.

```text
 current frame x_0 ─┐
                    ├─► text-conditioned video diffusion ─► x_1, x_2, ..., x_H   (a video plan)
 "stack the blocks" ┘                                              │
                                                                   ▼
                                       inverse dynamics g_ψ(x_t, x_{t+1}) ─► a_t   (executable actions)
```

1. **Plan as video.** Given the current observation and a text goal, a video diffusion model
   generates a short video of the task being accomplished. Conditioning on the first frame keeps the
   plan consistent with the actual scene. A temporal super-resolution stage fills in intermediate
   frames.
2. **Inverse dynamics.** A separate, small model \(g_\psi(\mathbf{x}_t, \mathbf{x}_{t+1})\) predicts the
   action that moves the scene from one frame to the next. It is trained by supervised learning on a
   modest amount of action-labelled data.
3. **Execute** the inferred actions (optionally replanning in closed loop).

Why do it this way?

- **A universal interface.** Images are a shared space for robots with different bodies and action
  spaces; only the small inverse dynamics model is embodiment-specific.
- **Combinatorial generalisation through language.** New combinations of objects and goals can be
  described in text.
- **Internet knowledge transfer.** The video model can be pretrained on internet video and language,
  which carries a great deal of knowledge about how objects move and are manipulated.

The risk is equally clear: if the generated plan is physically impossible (an object teleports, a
gripper passes through a block), the inverse dynamics model will produce actions that cannot achieve
it.

!!! note "Two directions of the same model"
    A **forward** model predicts \(x_{t+1}\) from \(x_t\) and \(a_t\). An **inverse** model predicts
    \(a_t\) from \(x_t\) and \(x_{t+1}\). UniPi generates states first and recovers actions with an inverse
    model. Week 9's latent action models learn an inverse model **without** any action labels.


## Navigation World Models

Bar et al.'s **Navigation World Models** (NWM, 2024) apply action-conditioned video prediction to
visual navigation. The model is a **Conditional Diffusion Transformer** (CDiT) of up to 1 billion
parameters, trained on egocentric videos from both humans and robots, which predicts future frames
given past frames and **navigation actions** (translation and rotation of the camera).

NWM is used as an MPC world model:

- In **familiar** environments it imagines the trajectories produced by candidate action sequences
  and scores whether each reaches the goal image. It can plan from scratch with CEM-style search, or
  **rank** trajectories proposed by an existing navigation policy.
- Because planning is an explicit optimisation, new **constraints** can be added at test time (for
  example "do not turn left in the first steps"), which a fixed, supervised policy cannot accommodate.
- In **unfamiliar** environments it can imagine plausible trajectories from a single input image,
  using visual priors learned from diverse video.

The CDiT design is worth noting: instead of attending over all tokens of all context frames jointly,
the target frame's tokens attend to the context frames through cross-attention, which keeps compute
manageable as the context grows.


## Failure modes and demo with an open video diffusion model

Video world models fail in characteristic ways. Recognising them is a core skill for this half of
the course.

| Failure | What you see | Why it happens |
| --- | --- | --- |
| **Hallucinated or vanishing objects** | Objects appear from nowhere or disappear when occluded | The model has no explicit object memory; occluded content must be regenerated |
| **Long-horizon inconsistency** | A room changes layout when the camera turns back | Limited context window; earlier frames are forgotten |
| **Autoregressive drift** | Quality degrades over successive generated chunks | Small errors in generated frames become inputs for the next chunk (compounding error, Week 1) |
| **Physics violations** | Objects interpenetrate, liquids pour wrongly, momentum is not conserved | Training maximises visual plausibility, not physical correctness |
| **Weak action following** | The video looks fine but ignores the commanded action | Conditioning signal is weak relative to the visual prior; actions are rare in training data |

!!! example "Demo: probing an open video model"
    In lecture the instructor runs an open image-to-video diffusion model through Hugging Face
    Diffusers. Useful probes:

    - **Counterfactual prompts.** Same first frame, two instructions ("the ball rolls left", "the
      ball rolls right"). Does the outcome change accordingly?
    - **Occlusion.** Prompt a scene where an object passes behind another. Does it reappear intact?
    - **Simple physics.** A dropped object: does it accelerate downwards and stop at the floor?
    - **Long rollouts.** Chain several generations, each conditioned on the last frame of the
      previous one, and watch for drift.


## Key equation

An action-conditioned video world model samples future frames from

\[
    p_\theta(\mathbf{x}_{t+1:t+H} \mid \mathbf{x}_{1:t}, \mathbf{a}_{t:t+H-1}),
\]

and an inverse dynamics model recovers actions from a generated plan:
\(\hat{\mathbf{a}}_t = g_\psi(\mathbf{x}_t, \mathbf{x}_{t+1})\).

Classifier-free guidance strengthens the conditioning at sampling time:

\[
    \hat\epsilon = \epsilon_\theta(\mathbf{x}_\tau, \varnothing) + w \left[\epsilon_\theta(\mathbf{x}_\tau, \mathbf{c}) - \epsilon_\theta(\mathbf{x}_\tau, \varnothing)\right].
\]


## Code sketch

```bash
pip install diffusers transformers accelerate
# See the Diffusers docs for open video generation pipelines
```

Image-to-video generation with an open model (a GPU with plenty of memory is needed):

```python
import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import load_image, export_to_video

pipe = CogVideoXImageToVideoPipeline.from_pretrained(
    "THUDM/CogVideoX-5b-I2V", torch_dtype=torch.bfloat16).to("cuda")
image = load_image("first_frame.png")
for prompt in ["the ball rolls to the left", "the ball rolls to the right"]:   # counterfactual probe
    frames = pipe(image=image, prompt=prompt, num_frames=49, guidance_scale=6.0).frames[0]
    export_to_video(frames, prompt.replace(" ", "_") + ".mp4", fps=8)
```


## Open source tools

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers): video pipelines for open video diffusion models.
- [NVIDIA Cosmos](https://github.com/nvidia-cosmos): Week 10 models (instructor demo only).


## Summary

- A video model becomes a world model when its predictions respond correctly to actions or
  interventions: low-level controls, language instructions or goal images.
- Large video world models are usually latent diffusion models conditioned on past frames and
  actions, often with classifier-free guidance.
- UniSim unifies diverse datasets into one action-conditioned simulator and trains policies inside it
  that transfer zero-shot to the real world.
- UniPi plans by generating a video of the task from a text goal, then recovers actions with a small
  inverse dynamics model.
- Navigation World Models use a conditional diffusion Transformer to imagine and rank navigation
  trajectories, and can accept new constraints at planning time.
- Characteristic failures: hallucinated or vanishing objects, long-horizon inconsistency,
  autoregressive drift, physics violations and weak action following.


## Check your understanding

??? question "What makes a video generator a world model rather than only a video model?"
    It must respond correctly to actions or interventions, so that its predictions can be used for decision making, not just look plausible.

??? question "In the UniPi recipe, what does the inverse dynamics model do?"
    It infers the action that moves the scene from one generated frame to the next, turning a generated video plan into executable actions.

??? question "Why can Navigation World Models add a new constraint at test time when a supervised navigation policy cannot?"
    NWM chooses actions by explicit optimisation over imagined trajectories, so a constraint can be added to the objective. A supervised policy's behaviour is fixed by its training data.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** Which property most clearly distinguishes a video world model from an ordinary video generator?

- A. Higher image resolution
- B. Its predictions change appropriately when the conditioning action or intervention changes
- C. It is trained on more data
- D. It generates longer videos

??? success "Answer"
    **B.** A world model must answer "what if I do \(a\)?". Resolution, data size and length (A, C,
    D) say nothing about responsiveness to actions.

**Q2.** In classifier-free guidance with weight \(w > 1\), what happens at sampling time?

- A. The model ignores the condition
- B. Two separate models are trained on different datasets
- C. The prediction is pushed beyond the conditional estimate, away from the unconditional one, strengthening the effect of the condition
- D. The number of denoising steps is multiplied by \(w\)

??? success "Answer"
    **C.** \(\hat\epsilon = \epsilon(\varnothing) + w[\epsilon(c) - \epsilon(\varnothing)]\) extrapolates
    in the direction the condition pushes. One model is trained with the condition randomly dropped
    (B is wrong).

**Q3.** What was UniSim's main idea for building a general simulator from available data?

- A. Collect one huge dataset of robot actions
- B. Combine datasets that each cover a different aspect of experience (objects, robot actions, navigation, language) by treating their different signals as actions
- C. Use only synthetic data from a game engine
- D. Use a physics engine instead of learning

??? success "Answer"
    **B.** No single dataset covers everything, so UniSim unifies heterogeneous datasets under one
    action-conditioned interface.

**Q4.** What did UniSim demonstrate about policies trained entirely inside its simulator?

- A. They could only be evaluated inside the simulator
- B. They needed extensive real-world fine-tuning
- C. They worked only in Atari
- D. Both a vision-language planner and a low-level RL policy transferred zero-shot to the real world

??? success "Answer"
    **D.** The paper reports zero-shot real-world deployment of policies trained purely in simulation.

**Q5.** In UniPi, how are executable robot actions obtained?

- A. A small inverse dynamics model infers the action between consecutive generated frames
- B. The video model outputs joint torques directly
- C. A human labels the generated video
- D. MCTS over discrete actions

??? success "Answer"
    **A.** UniPi generates a video plan, then an inverse dynamics model \(g_\psi(x_t, x_{t+1})\)
    recovers actions.

**Q6.** Which is an advantage of using images as the interface between the planner and the robot, as UniPi does?

- A. It removes the need for any action-labelled data
- B. It guarantees physically correct plans
- C. Robots with different bodies and action spaces share the same image space; only the small inverse dynamics model is embodiment-specific
- D. It makes planning instantaneous

??? success "Answer"
    **C.** The inverse model still needs some action labels (A), plans can be physically wrong (B),
    and video generation is slow (D).

**Q7.** A forward dynamics model predicts \(x_{t+1}\) from \((x_t, a_t)\). What does an inverse dynamics model predict?

- A. \(x_t\) from \(x_{t+1}\)
- B. \(a_t\) from \((x_t, x_{t+1})\)
- C. The reward from \(a_t\)
- D. \(x_{t+2}\) from \(x_t\)

??? success "Answer"
    **B.** It infers which action caused the observed transition.

**Q8.** How does Navigation World Models choose a path to a goal image?

- A. It imagines the outcomes of candidate action sequences and scores whether they reach the goal, either searching from scratch or ranking trajectories proposed by a policy
- B. It looks up the path in a pre-built map
- C. It uses a hand-coded A* planner on a known map
- D. It copies human trajectories exactly

??? success "Answer"
    **A.** NWM is an MPC-style world model: imagine, score, choose.

**Q9.** A video world model is asked to turn the camera away from a table and then back again; the table now has different objects on it. Which failure mode is this?

- A. Weak action following
- B. Physics violation
- C. Long-horizon inconsistency (limited memory of earlier frames)
- D. Classifier-free guidance

??? success "Answer"
    **C.** Content that leaves the context window must be regenerated, and nothing forces it to
    match what was seen before.

**Q10.** Why do video models trained only to maximise visual plausibility often violate physics?

- A. Physics cannot be represented by neural networks
- B. The training objective rewards matching the training distribution's appearance, which does not require learning the underlying physical laws, especially for rare or out-of-distribution situations
- C. Video data contains no physical motion
- D. Diffusion models cannot generate motion

??? success "Answer"
    **B.** Plausibility on typical data does not guarantee correct physics in new situations. Week 12
    examines this with controlled experiments.


## Further reading

- [Yang et al. (2023), *Learning Interactive Real-World Simulators* (UniSim)](https://arxiv.org/abs/2310.06114)
- [Du et al. (2023), *Learning Universal Policies via Text-Guided Video Generation* (UniPi)](https://arxiv.org/abs/2302.00111)
- [Bar et al. (2024), *Navigation World Models*](https://arxiv.org/abs/2412.03572)
- [Brooks et al. (2024), *Video Generation Models as World Simulators* (OpenAI technical report)](https://openai.com/index/video-generation-models-as-world-simulators/)
