# Week 8: Action-Conditioned Video Models as Simulators

## Learning objectives

By the end of this week, you should be able to:

- Distinguish a video model from a world model using the counterfactual test, and design probes
  that apply the test to an open video model. *(understand, create)*
- Compute a classifier-free guided prediction and explain how the guidance weight trades action
  following against faithfulness to the data. *(apply, analyse)*
- Compare three ways of using a video model in decision making (simulator, video plan, scorer of
  plans) and choose one for a stated task. *(evaluate)*
- Diagnose the characteristic failures of video world models from their symptoms. *(analyse)*

## Scope and prerequisites

Week 6 (diffusion, tokenizers, Transformers), Week 3 (MPC with CEM) and Week 1 (Dyna and
compounding error). This week moves from world models trained for one agent in one environment to
**general-purpose video models** trained on large and varied video collections.

## Before this week

??? question "What makes a conditional diffusion model of frames a world model (Week 6)?"
    Its denoiser is conditioned on past frames **and the action**, so that sampling predicts the next
    frame under that action.

??? question "Why do errors compound when a learned model is rolled out for many steps (Week 1)?"
    Each prediction becomes the input of the next, so an early error shifts later inputs away from
    the data the model was trained on, where its errors are larger.

## Conditioning and the counterfactual test

Text-to-video models produce realistic clips, and it has been argued that scaling video generation is
a path towards general-purpose simulators of the physical world. That claim should be examined, not
assumed.

A video model that continues a clip, \(p_\theta(o_{t+1:t+H} \mid o_{1:t})\), models **passive**
dynamics: what usually happens next. By the definition of Week 1, it becomes a world model only when
it is **conditioned on an action or intervention** \(c\):

\[
    p_\theta(o_{t+1:t+H} \mid o_{1:t},\, c).
\]

The conditioning can take several forms.

| Conditioning | Example | Who can use it |
| --- | --- | --- |
| Low-level control | gripper displacement, steering and throttle, camera motion | controllers, reinforcement learning agents |
| Language instruction | "open the drawer" | high-level planners, people |
| Goal image | a picture of the desired outcome | goal-conditioned planners |

The test of a world model is **counterfactual**: from the same history, different actions should
lead to correspondingly different futures. A model that ignores the action and produces a plausible
continuation fails the test, however realistic its frames are. Realism and action following are
separate properties, and must be measured separately.

### How conditioning is implemented

In a diffusion model the denoiser receives the conditioning as extra input. Past frames are supplied
as context (concatenated or as tokens); actions and text are embedded and injected through attention
or by modulating normalisation layers. Most large models generate in the compressed latent space of
a **video tokenizer** (Week 6), which makes generation affordable.

### Classifier-free guidance

The conditioning signal is often weak relative to what the model has learned about how videos
usually look. **Classifier-free guidance** strengthens it. During training the condition is replaced
by a null token \(\varnothing\) for a random fraction of examples (for example 10%), so that one
network learns both a conditional and an unconditional noise prediction. At sampling time the two are
combined with a guidance weight \(\omega\):

\[
    \hat\epsilon = \epsilon_\theta(x_n, n, \varnothing) + \omega\,\bigl[\epsilon_\theta(x_n, n, c) - \epsilon_\theta(x_n, n, \varnothing)\bigr].
\]

With \(\omega = 0\) the condition is ignored; with \(\omega = 1\) the model samples from the conditional
distribution it learned; with \(\omega > 1\) it moves further in the direction that distinguishes the
condition. Typical image and video models use weights between about 3 and 10.

!!! example "Worked example: one guided prediction"
    At some noise step the unconditional prediction is \(0.2\) and the conditional prediction is
    \(0.5\). With \(\omega = 3\), \(\hat\epsilon = 0.2 + 3 \times (0.5 - 0.2) = 1.1\): the guided
    prediction lies beyond both, extrapolating the effect of the condition.

Guidance is not free. It makes samples follow the condition more strongly than the data did and
reduces their diversity. For a picture generator this is often what users want; for a **simulator**,
which should reproduce how the world actually responds, it is a distortion. The runnable example
measures both effects.

??? note "Source: classifier-free guidance"
    J. Ho and T. Salimans, "Classifier-Free Diffusion Guidance", NeurIPS 2021 Workshop on Deep
    Generative Models, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598). The argument that video
    generation can lead to world simulators: T. Brooks et al., "Video Generation Models as World
    Simulators", OpenAI technical report, 2024,
    [openai.com](https://openai.com/index/video-generation-models-as-world-simulators/).

## Three uses of a video model in decision making

![A video model used as a simulator, as a video planner with inverse dynamics, and as a scorer of candidate action sequences.](assets/figures/w8-uses.svg)

### 1. A simulator for training policies

A policy acts in the video model, which returns the next frames; the policy is trained on this
generated experience, as in the Dyna loop of Week 1. The difficulty is data: no single dataset covers
both rich scenes and densely sampled actions. One response is to train a single model on many kinds
of data at once, treating motor commands, camera motions and text descriptions all as kinds of
"action" input: image collections supply objects and scenes, robot data supplies low-level actions,
navigation data supplies movement, and captioned video supplies language. Policies trained entirely
in such a model, both a high-level planner that issues language instructions and a low-level control
policy, have been transferred to real robots without further training.

??? note "Source: a learned simulator from varied data"
    S. Yang et al., "Learning Interactive Real-World Simulators", ICLR 2024,
    [arXiv:2310.06114](https://arxiv.org/abs/2310.06114) (UniSim).

### 2. A video plan followed by inverse dynamics

Decision making can itself be cast as conditional video generation.

1. **Plan as video.** Given the current frame and a text goal ("stack the blocks"), a video model
   generates a short video of the task being done. Conditioning on the current frame keeps the plan
   consistent with the actual scene.
2. **Inverse dynamics.** A small, separate model \(I_\eta(o_t, o_{t+1})\) predicts the action that
   takes the scene from one frame to the next. A **forward** model predicts the next frame from a
   frame and an action; an **inverse** model predicts the action from two frames. It is trained by
   supervised learning on a modest amount of data with recorded actions.
3. **Execute** the recovered actions, replanning as needed.

The design has a clear advantage: frames are a common interface for robots with different bodies,
so only the small inverse dynamics model depends on the robot, and the video model can be pretrained
on internet video. It also has a clear risk: if the generated plan is physically impossible (an
object teleports, a gripper passes through a block), the inverse model returns actions that cannot
achieve it. Week 9 learns an inverse model **without** any recorded actions.

??? note "Source: video plans and inverse dynamics"
    Y. Du et al., "Learning Universal Policies via Text-Guided Video Generation", NeurIPS 2023,
    [arXiv:2302.00111](https://arxiv.org/abs/2302.00111) (UniPi).

### 3. A scorer of candidate plans

The video model imagines the outcome of each candidate action sequence, and a score (for example,
similarity of the final imagined frame to a goal image) selects the best; the first action is
executed and the process repeats. This is MPC (Week 3) with a video model. Candidates can come from
CEM, or from an existing policy whose proposals the model ranks. Because the decision is an explicit
optimisation, **new constraints** can be added at test time, such as "do not turn left in the first
two seconds", by changing the score; a policy trained by supervised learning would have to be
retrained.

??? note "Source: a video model as a scorer for navigation"
    A. Bar, G. Zhou, D. Tran, T. Darrell and Y. LeCun, "Navigation World Models", CVPR 2025,
    [arXiv:2412.03572](https://arxiv.org/abs/2412.03572) (a conditional diffusion Transformer of up
    to 1 billion parameters, trained on egocentric video from people and robots, conditioned on camera
    translation and rotation; used to plan from scratch and to rank a navigation policy's proposals).

| Use | What the video model must get right | Main cost |
| --- | --- | --- |
| Simulator | the response to every action the policy tries, over long rollouts | very many generated frames during training |
| Video plan | one physically feasible video of the task | an inverse dynamics model per robot; plan errors pass straight to actions |
| Scorer | the relative outcomes of a few candidates | one rollout per candidate at every decision |

## Characteristic failures

Video world models fail in recognisable ways, and recognising them is a core skill for the rest of
the course.

| Failure | What you see | Why it happens |
| --- | --- | --- |
| Objects appear or vanish | an occluded object does not come back, or a new one appears | no explicit memory of objects; occluded content is regenerated |
| Inconsistency over long horizons | a room has a different layout when the camera turns back | earlier frames have left the model's context |
| Drift | quality degrades over successive generated segments | generated frames become inputs, and errors compound |
| Physically impossible motion | objects pass through each other; momentum is not conserved | the training loss rewards visual plausibility, not physical correctness |
| Weak action following | the video looks fine but ignores the commanded action | the conditioning is weak relative to what videos usually look like; actions are rare in the data |

!!! example "Demonstration: probing an open video model"
    In lecture the instructor runs an open image-to-video diffusion model through Hugging Face
    Diffusers, and students predict each result before it is shown.

    - **Counterfactual prompts.** The same first frame with "the ball rolls to the left" and "the
      ball rolls to the right". Do the outcomes differ accordingly?
    - **Occlusion.** An object passes behind another. Does it reappear unchanged?
    - **Simple physics.** A dropped object. Does it accelerate downwards and stop at the floor?
    - **Long rollouts.** Chain several generations, each starting from the last frame of the
      previous one, and watch for drift.

    ```python
    import torch
    from diffusers import CogVideoXImageToVideoPipeline
    from diffusers.utils import load_image, export_to_video

    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        "THUDM/CogVideoX-5b-I2V", torch_dtype=torch.bfloat16).to("cuda")
    image = load_image("first_frame.png")
    for prompt in ["the ball rolls to the left", "the ball rolls to the right"]:
        frames = pipe(image=image, prompt=prompt, num_frames=49, guidance_scale=6.0).frames[0]
        export_to_video(frames, prompt.replace(" ", "_") + ".mp4", fps=8)
    ```

    A GPU with plenty of memory is required; the lecture shows pre-generated results if none is
    available.

## Runnable example: guidance and the counterfactual test

The program below is runnable with NumPy alone: [week8_guidance.py](examples/week8_guidance.py).
A toy model predicts where a ball ends up after "push left" or "push right". In the data the push
has a real but weak effect: after "push right" the ball ends on the right in 70% of clips and is
blocked in 30%. Exact noise predictors make training unnecessary. The program samples from the
**same starting noise** under both actions, so it can apply the counterfactual test directly.

```python
--8<-- "week8_guidance.py"
```

Output:

```text
guidance w | follows 'right' | outcome differs between actions | spread | mean of the 'right' mode
    0.0    |      48.7%      |              0.0%              |  0.28  |  1.99
    1.0    |      68.8%      |             39.3%              |  0.29  |  1.99
    3.0    |      92.9%      |             85.4%              |  0.24  |  2.09
    7.0    |      99.7%      |             99.5%              |  0.18  |  2.31
```

- With \(\omega = 0\) the model ignores the action: from the same noise, both actions give the same
  outcome every time. Its samples are realistic, and it fails the counterfactual test completely.
- With \(\omega = 1\) the model reproduces the data: about 70% of pushes succeed.
- With \(\omega = 3\) and \(\omega = 7\) the pushes almost always succeed, the spread shrinks from 0.3 to
  0.18, and the mode moves from 2.0 to 2.3. The model now follows the action more strongly than the
  world does. A policy trained in it would learn that pushes never fail, and would not prepare for
  the blocked case.

## Practice problems

??? question "Problem 1: designing an evaluation of action following"
    You are given an open image-to-video model that accepts a first frame and a text instruction,
    and 50 first frames of a tabletop scene.

    1. Design a counterfactual probe: the pairs of instructions you will use and the quantity you
       will measure in each pair of generated videos (for example, the direction of an object's
       motion obtained with an off-the-shelf tracker).
    2. Define one number that summarises action following over the 50 frames, and the value it
       would take for a model that ignores the instruction.
    3. Describe how you would measure the effect of the guidance weight on both action following and
       faithfulness, and state the result you expect from this week's runnable example.

??? question "Problem 2: when guidance cannot help"
    Change the weights in `week8_guidance.py` so that the push has **no** effect in the data
    (50% and 50% after both actions).

    1. Predict the action following and the counterfactual rate at \(\omega = 7\), before running it.
    2. Run it and explain the result from the guidance formula.
    3. What does this imply about using guidance to fix weak action following in a model trained on
       data where actions were rarely recorded?

## Summary

- A video model becomes a world model when it is conditioned on actions. The counterfactual test,
  different futures from the same history under different actions, separates the two; realism alone
  does not.
- Classifier-free guidance trains one network with and without the condition and extrapolates
  between them. Weights above 1 strengthen action following but exaggerate the action's effect and
  reduce diversity, which distorts a simulator.
- A video model can serve as a simulator for training policies, as a planner whose video is turned
  into actions by an inverse dynamics model, or as a scorer of candidate plans in MPC; each places
  different demands on the model.
- Characteristic failures are vanishing objects, inconsistency over long horizons, drift, physically
  impossible motion and weak action following.

## Check your understanding

??? question "What is the counterfactual test for a video world model?"
    From the same history, give different actions and check that the predicted futures differ in the
    way the actions imply.

??? question "In a video plan with inverse dynamics, which component depends on the robot's body?"
    Only the small inverse dynamics model, which maps pairs of frames to the robot's actions.

??? question "Why can a video model used as a scorer accept new constraints at test time?"
    The decision is an optimisation over candidate actions, so a constraint can be added to the score
    without retraining.

## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check
your reasoning against the feedback for every option.

**Q1.** Which observation shows that a video model is a world model rather than a model of passive video?

- A. Its frames are rated as more realistic than those of earlier video models
- B. The same first frames with different actions give different videos
- C. It can continue a clip for much longer than it was trained to generate
- D. It was trained on far more video than any previous model of its kind

??? success "Answer"
    **B.** A world model predicts the consequences of actions. Only a counterfactual comparison,
    the same history with different actions, tests that.

    - A: Realism and action following are separate properties; a realistic model can ignore actions.
    - C: Long continuations test consistency, not whether actions are followed.
    - D: The amount of training data says nothing about whether actions affect the output.

**Q2.** In the runnable example with guidance weight \(\omega = 0\), the two actions lead to different outcomes in 0% of cases. What does this show?

- A. Without guidance the action is ignored, so the counterfactual test fails
- B. The two actions have identical effects in the data, so the outcome is the same
- C. The sampler is deterministic, so it gives the same output for any input at all
- D. The samples are unrealistic, so the outcomes cannot be compared across actions

??? success "Answer"
    **A.** With \(\omega = 0\) only the unconditional prediction is used, so the action has no
    influence; from the same noise both actions produce the same sample.

    - B: In the data the push succeeds 70% of the time, so the actions do have different effects.
    - C: The sampler is deterministic given the noise and the action, but with \(\omega = 1\) the same
      noise gives different outcomes for different actions.
    - D: The samples are realistic: they lie near the two modes with the right spread.

**Q3.** In the runnable example, guidance weight 7 makes pushes succeed 99.7% of the time, although they succeed 70% of the time in the data. What is the main risk of training a policy in this model?

- A. The policy learns that pushes never fail and is unprepared when they do
- B. The policy cannot learn at all, because the guided samples are too noisy
- C. The policy learns to push left, because the guided model favours that side
- D. The policy trains more slowly, because guided sampling needs more steps

??? success "Answer"
    **A.** Guidance exaggerates the effect of the action. A policy trained in the guided model sees a
    world in which pushes almost always work, and never learns to handle a blocked push.

    - B: The guided samples are less noisy than the data, not more: their spread shrinks to 0.18.
    - C: Guidance strengthens whichever action is given; it does not favour one side.
    - D: Guidance changes the noise prediction at each step, not the number of steps.

**Q4.** At some noise step a model's unconditional noise prediction is 0.2 and its conditional prediction is 0.5. What is the guided prediction with \(\omega = 3\)?

- A. 0.9
- B. 1.5
- C. 0.35
- D. 1.1

??? success "Answer"
    **D.** \(\hat\epsilon = 0.2 + 3 \times (0.5 - 0.2) = 1.1\).

    - A: This is \(\omega\) times the difference, \(3 \times 0.3\), without adding the unconditional
      prediction.
    - B: This multiplies the conditional prediction by 3, ignoring the unconditional prediction.
    - C: This averages the two predictions, which is guidance with \(\omega = 0.5\).

**Q5.** Why is the condition replaced by a null token for a random fraction of training examples in classifier-free guidance?

- A. To make the model robust to missing actions in data collected by robots
- B. To reduce training time, because unconditioned examples are cheaper
- C. So one network learns both conditional and unconditional predictions
- D. To stop the model memorising the conditions of the training examples

??? success "Answer"
    **C.** Guidance needs both predictions at sampling time. Dropping the condition sometimes trains
    the same network to make the unconditional prediction too.

    - A: Robustness to missing actions may be a side effect, but it is not why guidance needs it.
    - B: A null token costs the same computation as a real condition.
    - D: Dropping the condition is not a regulariser against memorisation in this method.

**Q6.** A company has robots with four different arm designs and a large video model pretrained on internet video. Why might it choose to plan as video and recover actions with inverse dynamics?

- A. The video model can generate the action commands for each arm directly
- B. Inverse dynamics removes the need to check that generated videos are feasible
- C. Video plans need no conditioning on the current frame, so they are cheaper
- D. Only the small inverse dynamics model must be trained separately for each arm

??? success "Answer"
    **D.** Frames are a shared interface, so the video model serves all four arms. Only the small
    inverse model, which maps pairs of frames to one arm's commands, depends on the robot.

    - A: The video model generates frames, not commands; recovering commands is the inverse model's
      job.
    - B: Infeasible plans remain a risk: the inverse model returns actions that cannot achieve them.
    - C: Conditioning on the current frame is what keeps the plan consistent with the real scene.

**Q7.** A generated video plan shows the gripper passing through a block to reach an object behind it. What will the inverse dynamics model most likely do?

- A. Detect the impossible frames and ask the video model for a new plan
- B. Move the block aside first, because it has learned how blocks are moved
- C. Refuse to output actions, because the frames are outside its training data
- D. Output actions driving the gripper into the block, which cannot succeed

??? success "Answer"
    **D.** The inverse model maps each pair of frames to the action that seems to connect them. It
    has no notion of feasibility, so it follows the impossible plan into the block.

    - A: The inverse model is a regression from frame pairs to actions; it has no feasibility check.
    - B: Moving the block is not in the plan; the inverse model reproduces the motion it is shown.
    - C: Regression models output something for any input; they do not refuse.

**Q8.** A navigation robot must obey a new rule: "do not turn left in the first two seconds". Which use of a video model accommodates the rule without retraining anything?

- A. A policy trained in the video model as a simulator, run as it was trained
- B. A video plan generated once and converted to actions by inverse dynamics
- C. A scorer of candidate action sequences, with the rule added to the score
- D. A video model with stronger guidance, so that it follows actions better

??? success "Answer"
    **C.** The scorer chooses among candidates by explicit optimisation, so candidates that turn left
    early can be rejected by changing the score.

    - A: The trained policy has no input for the new rule; it would have to be retrained.
    - B: The video plan is conditioned on a goal, and nothing in the method enforces the rule.
    - D: Guidance strengthens the given conditioning but does not express a new constraint.

**Q9.** In a generated walkthrough, a kitchen has a different layout when the camera turns back to where it started. Which failure is this, and what causes it?

- A. Physically impossible motion, because the loss rewards plausibility
- B. Inconsistency over long horizons, as early frames left the context
- C. Weak action following, because camera motion is rare in the data
- D. Drift, because each generated frame is noisier than the previous one

??? success "Answer"
    **B.** The model can only keep what is in its context. Once the early frames have left it, it
    regenerates the kitchen plausibly but differently.

    - A: Nothing moves impossibly; the scene is regenerated differently.
    - C: The camera did turn back as commanded, so the action was followed.
    - D: Drift is a gradual loss of quality; here each frame is sharp but inconsistent with earlier
      ones.

**Q10.** A video world model produces sharp frames for the first few seconds, then increasingly smeared frames with each additional generated segment, whatever the action. Which failure is this?

- A. Weak action following, because the actions are ignored after a while
- B. Objects vanishing, because the model has no memory of earlier objects
- C. Drift, because errors in generated frames compound as inputs
- D. Physically impossible motion, because the training loss ignores physics

??? success "Answer"
    **C.** Gradual degradation with each generated segment is the signature of compounding error:
    each segment is generated from slightly wrong frames, and the errors accumulate.

    - A: The symptom is a loss of image quality, which happens whatever the action.
    - B: Vanishing objects affect particular objects, not the sharpness of the whole frame.
    - D: The symptom is smearing, not motion that breaks physical laws.

## Open source tools

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers): pipelines for open
  image-to-video and text-to-video diffusion models, including CogVideoX.
- [Navigation World Models](https://github.com/facebookresearch/nwm): official code and models for
  the navigation scorer.

## Further reading

- [Ho and Salimans (2022), *Classifier-Free Diffusion Guidance*](https://arxiv.org/abs/2207.12598)
- [Yang et al. (2024), *Learning Interactive Real-World Simulators*](https://arxiv.org/abs/2310.06114)
- [Du et al. (2023), *Learning Universal Policies via Text-Guided Video Generation*](https://arxiv.org/abs/2302.00111)
- [Bar et al. (2025), *Navigation World Models*](https://arxiv.org/abs/2412.03572)
- [Brooks et al. (2024), *Video Generation Models as World Simulators*](https://openai.com/index/video-generation-models-as-world-simulators/)
