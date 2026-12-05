# Week 11: World Models in Robotics and Autonomous Driving

## Learning objectives

By the end of this week, you should be able to:

- Explain how DreamerV-style world models enable real-robot learning with little data.
- Describe how driving world models are conditioned on actions, text and trajectories.
- Discuss evaluation and safety for world-model-based training of real systems.


## Scope and prerequisites

Weeks 4, 5 and 8. This week takes the ideas of the course off the simulator and onto physical
systems, where data is slow to collect and mistakes have real costs.


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | The cost of real-world data and the sim-to-real gap |
| 20 min | DayDreamer: Dreamer on physical robots |
| 25 min | Driving world models: GAIA-1 and Vista |
| 15 min | Evaluation and safety in safety-critical settings |
| 15 min | Worked example: robot datasets and policies with LeRobot |


## The cost of real-world data and the sim-to-real gap

Model-free RL on Atari or MuJoCo typically uses millions of environment steps. On a real robot at
10–50 control steps per second, a million steps is between about 6 and 28 hours of **continuous**
operation, ignoring resets, battery changes, broken parts and human supervision. Many algorithms need
far more. Real-world learning therefore has three options:

1. **Learn in a hand-built simulator, then transfer** (sim-to-real). Physics simulators are fast and
   safe, but never match reality exactly: friction, contact, motor dynamics, sensor noise and visual
   appearance differ. The mismatch is the **sim-to-real gap**. Common remedies are **domain
   randomisation** (train across many randomised simulator parameters so that reality looks like one
   more variation) and **system identification** (fit simulator parameters to real data).
2. **Learn directly on the real system, efficiently.** This is where agent world models (Weeks 3–5)
   shine: learn a model from the real data collected so far, and train the policy mostly in
   imagination.
3. **Learn a simulator from real data**: a generative world model of the real world (Weeks 8–10),
   used to train or evaluate policies. In driving, this is an active industrial approach.

Option 2 is a world model learned from scratch on the robot; option 3 is a world model learned from
large logged datasets. This lecture covers both.


## DayDreamer: Dreamer on physical robots

Wu et al.'s **DayDreamer** (2022) applied DreamerV2-style world-model learning (Week 4) directly to
four physical robots, learning **online in the real world, with no simulator**:

| Robot | Task | Result |
| --- | --- | --- |
| Quadruped (Unitree A1) | Roll off its back, stand up and walk from scratch, without resets | About 1 hour of real time |
| Same quadruped, pushed | Withstand pushes or roll over and get up again | Adapted within about 10 minutes |
| Two robot arms | Pick and place multiple objects from camera images and sparse rewards | Approached human teleoperator performance |
| Wheeled robot | Navigate to a goal using only camera images | Learned, resolving ambiguity about its own orientation |

The same hyperparameters were used across all experiments.

### Why it works

- **Sample efficiency.** Each real transition trains the world model, and the policy is trained on
  many imagined trajectories per real step (Dyna, Week 1).
- **Asynchronous learning.** A **learner** process continuously trains the world model and the
  actor-critic on the replay buffer, while an **actor** process runs the latest policy on the robot.
  Training does not pause the robot and the robot does not wait for training.
- **Multimodal fusion.** The RSSM encoder can combine camera images with proprioception (joint angles,
  IMU readings) into one latent state.
- **Learning the robot's own dynamics.** The world model learns how this particular robot's motors
  and contacts behave, which avoids the sim-to-real gap entirely.

!!! note "What made the quadruped hard"
    Walking from scratch without resets means the robot must learn to recover from every fall by
    itself. The world model is trained on whatever states the robot actually visits, including
    falls, so its imagination naturally covers recovery.


## Driving world models: GAIA-1 and Vista

Autonomous vehicles have a different data situation from a lab robot: fleets log **enormous**
amounts of driving video, but rare, dangerous events (a child running into the road) are almost
absent and cannot be collected deliberately. A generative world model trained on fleet data can
synthesise such scenarios, and can serve as a closed-loop simulator for testing a driving policy.

### GAIA-1

Hu et al.'s **GAIA-1** (Wayve, 2023) is a generative world model for driving with three input
modalities: **video**, **text** and **action** (ego-vehicle speed and curvature). It follows the
autoregressive recipe of Weeks 6 and 10:

1. Encode each input as discrete tokens (image tokenizer for video frames, embeddings for text and
   actions).
2. Train a Transformer world model to **predict the next image token** given all previous tokens,
   framing world modelling as unsupervised sequence modelling.
3. Decode predicted tokens back to high-quality video with a **video diffusion decoder**.

Because action and text are inputs, a user can **control** the ego vehicle ("turn left") and scene
features ("it is raining", "a bus is approaching"). The authors report emergent capabilities such as
learning high-level scene structure and dynamics, contextual awareness, generalisation and an
understanding of scene geometry, and the ability to imagine multiple plausible futures from the same
past.

### Vista

Gao et al.'s **Vista** (2024) builds on an open video diffusion model and focuses on **fidelity**
and **controllability**:

- **High fidelity**: it predicts real-world driving dynamics at high resolution, with losses that
  emphasise moving instances and structural detail and conditioning on several past frames to keep
  motion coherent.
- **Versatile control**: high-level intentions (a command such as "turn right", or a goal point) and
  low-level manoeuvres (trajectory, steering angle and speed) through one unified interface.
- **A reward from the world model itself**: Vista estimates how good an action is from its **own
  uncertainty** about the resulting future, providing a generalisable reward for evaluating actions on
  real-world data without ground-truth actions.

The paper reports a 55% improvement in FID and 27% in FVD over the previous best driving world model,
and that it was preferred over a leading general-purpose video generator in over 70% of comparisons.

| | GAIA-1 | Vista |
| --- | --- | --- |
| Generator | Autoregressive Transformer over tokens, diffusion decoder | Latent video diffusion |
| Conditioning | Video, text, ego actions | Commands, goal points, trajectories, angle and speed |
| Distinctive feature | Text-controllable scene features | Uncertainty-based reward for evaluating actions |
| Openness | Paper only | Code and weights released |


## Evaluation and safety in safety-critical settings

When a learned world model is used to train or certify a real system, its errors become safety
issues. Three questions matter.

**1. Is the model accurate where it matters?** Visual quality metrics (FID, FVD) measure how realistic
frames look. They do not measure whether the model responds correctly to actions or whether rare
events behave plausibly. Useful additional checks:

- **Action following**: does the ego vehicle move as commanded? (Estimate motion from generated video
  and compare.)
- **Counterfactual consistency**: braking versus not braking should change whether a collision
  happens.
- **Agreement with reality**: do policies rank in the same order in the model as on real or held-out
  logged data?

**2. How large is the policy evaluation error?** A policy's return estimated in the model,

\[
    \hat J(\pi) = \mathbb{E}_{p_\theta,\, \pi}\!\left[\sum_{t=0}^{H} \gamma^t r_t\right],
\]

differs from the true \(J(\pi)\) by an amount that grows with the model error and with the horizon
\(H\) (the MBPO argument from Week 3). It also grows when \(\pi\) visits states unlike the training
data, which is exactly what a new policy does.

**3. What happens out of distribution?** A model trained on normal driving has seen few crashes. If it
cannot represent a crash it may "smooth over" dangerous situations, and a policy evaluated in it
would look safer than it is. The model may also be exploited: an RL policy can find actions that the
model wrongly predicts to be safe.

!!! warning "A world model is not a safety case"
    Testing in a learned simulator is a useful complement to, not a replacement for, real-world
    testing, formal methods and conventional simulation. Uncertainty estimates (ensembles, Week 3;
    Vista's uncertainty reward) help flag where the model should not be trusted.


## Worked example: robot datasets and policies with LeRobot

Hugging Face's **LeRobot** library provides a common format for robot datasets (synchronised camera
video, joint states and actions), simulated environments, and implementations of policies including
ACT, Diffusion Policy, TD-MPC and vision-language-action models. It is a convenient place to see what
real robot data looks like and how it would be used to train a world model.

A world-model view of a robot dataset: each episode is a sequence of \((o_t, a_t)\) pairs. Training an
action-conditioned model on it means learning \(p(o_{t+1} \mid o_{\le t}, a_{\le t})\), the same
objective as in Weeks 2, 6 and 10, at a scale where a small model can be trained on a laptop GPU.
Things to inspect in a dataset:

- The **control frequency** and how many frames separate consecutive actions.
- The **action space** (joint positions, end-effector deltas or velocities).
- The **diversity** of scenes and behaviours, which bounds what any model trained on it can know.


## Key equation

A policy \(\pi\) evaluated in a learned simulator estimates

\[
    \hat J(\pi) = \mathbb{E}_{p_\theta,\, \pi}\!\left[\sum_{t=0}^{H} \gamma^t r_t\right],
\]

whose error grows with the model's deviation from the true dynamics.


## Code sketch

```bash
pip install 'lerobot[dataset]'
# Browse open robot datasets: https://huggingface.co/lerobot
```

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("lerobot/aloha_mobile_cabinet")
frame = dataset[0]                       # a dict of tensors for one time step
print(frame.keys())                      # camera images, observation.state, action, ...
print(frame["action"].shape)             # the action space of this robot
```


## Open source tools

- [LeRobot](https://github.com/huggingface/lerobot): robot datasets, simulators and policies.
- [TD-MPC2](https://github.com/nicklashansen/tdmpc2) and [DreamerV3](https://github.com/danijar/dreamerv3): reuse Weeks 4 and 5 on simulated robot tasks.
- [Vista](https://github.com/OpenDriveLab/Vista): official code and weights for the driving world model.


## Summary

- Real-world data is slow and costly; options are sim-to-real transfer, efficient learning on the
  real system, or learning a simulator from logged real data.
- DayDreamer applied Dreamer directly to four physical robots, teaching a quadruped to walk from
  scratch in about an hour with no simulator, using asynchronous acting and learning.
- GAIA-1 frames driving world modelling as next-token prediction over video, text and action tokens,
  with a diffusion decoder, and allows text and action control of generated scenes.
- Vista is a high-fidelity, versatilely controllable driving world model built on video diffusion,
  which also uses its own uncertainty as a reward for evaluating actions.
- For safety-critical use, check action following, counterfactual consistency, agreement with
  reality and out-of-distribution behaviour, not just visual realism.


## Check your understanding

??? question "Why does learning on the real robot avoid the sim-to-real gap?"
    The world model is fitted to the real robot's own data, so there is no hand-built simulator whose physics could differ from reality.

??? question "Why might a driving world model trained on fleet data make a policy look safer than it is?"
    Dangerous events are rare in the data, so the model may not represent them well and may smooth over situations that would really lead to a crash.

??? question "What does it mean for a world model to be counterfactually consistent?"
    Changing the action from the same starting situation changes the predicted outcome in the way reality would, for example braking avoids a collision that not braking causes.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** What is the sim-to-real gap?

- A. The difference between a simulator's physics and appearance and those of the real world, which can make a policy trained in simulation fail on the real system
- B. The time it takes to start a simulator
- C. The difference between training and test loss in supervised learning
- D. The gap between two robot arms

??? success "Answer"
    **A.** Unmodelled friction, contact, motor dynamics and visuals all contribute.

**Q2.** What does domain randomisation do?

- A. Collects real data in random locations
- B. Randomises the reward function
- C. Trains across many randomised simulator settings so the real world looks like one more variation
- D. Removes the simulator entirely

??? success "Answer"
    **C.** A policy robust to many simulated variations is more likely to cope with reality.

**Q3.** How long did DayDreamer's quadruped take to learn to roll over, stand up and walk from scratch in the real world?

- A. About 10 seconds
- B. About 1 hour
- C. About 1 week
- D. It needed a simulator first

??? success "Answer"
    **B.** About one hour, with no simulator and no resets. Adapting to pushes took about 10 more
    minutes.

**Q4.** Why does DayDreamer separate an actor process and a learner process?

- A. To use two different world models
- B. To avoid using a replay buffer
- C. To train the policy with supervised learning
- D. So that the robot keeps acting with the latest policy while the world model and actor-critic train continuously in parallel

??? success "Answer"
    **D.** Asynchrony means neither the robot nor training waits for the other, making efficient use
    of real time.

**Q5.** Which input modalities does GAIA-1 take?

- A. Video, text and ego-vehicle actions
- B. Lidar only
- C. HD maps and GPS only
- D. Audio and video

??? success "Answer"
    **A.** GAIA-1 tokenises video, text and action and predicts the next token.

**Q6.** How does GAIA-1 produce its final video frames?

- A. By rendering a 3D game engine scene
- B. Directly from the Transformer's continuous outputs, with no decoder
- C. By predicting discrete image tokens with a Transformer and decoding them with a video diffusion decoder
- D. By retrieving the closest real video clip

??? success "Answer"
    **C.** As with Cosmos's autoregressive models (Week 10), a diffusion decoder turns tokens into
    high-quality video.

**Q7.** What is distinctive about how Vista provides a reward?

- A. It uses a hand-written traffic rule engine
- B. It estimates the quality of an action from its own uncertainty about the resulting future, without ground-truth actions
- C. It asks human raters for every action
- D. It uses the game score

??? success "Answer"
    **B.** The world model's uncertainty acts as a generalisable reward signal on real-world data.

**Q8.** A driving world model achieves excellent FVD. Which conclusion is justified?

- A. Its generated videos are statistically similar to real videos in appearance and motion, but this does not show that it responds correctly to actions or handles rare events
- B. It is safe to certify a self-driving car with it
- C. It understands physics perfectly
- D. It never hallucinates objects

??? success "Answer"
    **A.** FVD measures distributional realism, not action following, counterfactual correctness or
    rare-event behaviour.

**Q9.** Why does the error of a policy evaluation \(\hat J(\pi)\) in a learned model tend to grow for a new policy that behaves unlike the data-collecting policy?

- A. The reward function changes
- B. The discount factor increases
- C. The model becomes smaller
- D. The new policy visits states and actions that are out of distribution for the model, where its predictions are less accurate

??? success "Answer"
    **D.** Model error is lowest where training data is dense; new behaviour leads elsewhere.

**Q10.** Which practice best addresses the risk that an RL policy exploits errors in a learned driving simulator?

- A. Train the policy for longer in the model
- B. Use model uncertainty (for example ensemble disagreement) to flag or penalise unreliable predictions, and validate the policy outside the learned model
- C. Remove all rare events from the data
- D. Use a higher video resolution

??? success "Answer"
    **B.** This echoes PETS and MBPO (Week 3): exploit-prone regions are where the model is
    uncertain, and a learned simulator is not a substitute for independent validation.


## Further reading

- [Wu et al. (2022), *DayDreamer: World Models for Physical Robot Learning*](https://arxiv.org/abs/2206.14176)
- [Hu et al. (2023), *GAIA-1: A Generative World Model for Autonomous Driving*](https://arxiv.org/abs/2309.17080)
- [Gao et al. (2024), *Vista: A Generalizable Driving World Model with High Fidelity and Versatile Controllability*](https://arxiv.org/abs/2405.17398)
