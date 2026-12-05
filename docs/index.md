# World Models

!!! warning "Preview course site"
    This site is still under heavy vetting and editing. Explanations, equations, code, and
    examples may change, and some material may contain errors. Do not treat this preview as the
    final course specification.

!!! note "Use of AI"
    Artificial intelligence tools were used to help generate, revise, and organize parts of these
    course notes and code. The material is being reviewed and edited by the course author, but
    students should still check calculations, citations, and runnable examples critically.

These notes introduce **world models**: learned models that predict how an environment changes
in response to actions, and that let an agent plan, learn and evaluate decisions in imagination.
These are lecture notes; the open source tools listed each week support worked examples and
optional self-study.
Each week ends with short "check your understanding" questions and a 10-question
multiple-choice quiz with worked answers.
The course runs for 12 weeks with one 1.5-hour lecture per week. It is grounded in public research
papers and open source tools, and assumes basic AI, calculus, linear algebra, and probability
and statistics.

## Course arc

| Part | Weeks | Theme |
| --- | --- | --- |
| I. Foundations | 1–3 | What a world model is; probabilistic latent dynamics; RL primer and learned models for control |
| II. World models for agents | 4–5 | Learning in imagination (Dreamer); planning with learned models (MuZero, TD-MPC) |
| III. Generative and representation world models | 6–10 | Tokenizers, Transformers and diffusion; predictive representations; video generation as simulation; playable world models; world foundation models |
| IV. Applications and critique | 11–12 | Robotics and driving; evaluation and open problems |

## Weeks

- [Week 1: What Is a World Model?](week-1/)
- [Week 2: Probabilistic Foundations: Latent Variable and State-Space Models](week-2/)
- [Week 3: RL Primer and Learning Dynamics Models for Control](week-3/)
- [Week 4: Learning Behaviours in Imagination: The Dreamer Family](week-4/)
- [Week 5: Planning with Learned Models: MuZero and TD-MPC](week-5/)
- [Week 6: The Generative Toolkit: Tokenizers, Transformers and Diffusion](week-6/)
- [Week 7: Predicting in Representation Space: JEPA](week-7/)
- [Week 8: Video Generation as World Simulation](week-8/)
- [Week 9: Interactive Generated Environments: Playable World Models](week-9/)
- [Week 10: World Foundation Models for Physical AI](week-10/)
- [Week 11: World Models in Robotics and Autonomous Driving](week-11/)
- [Week 12: Do World Models Understand the World? Evaluation and Open Problems](week-12/)

## Course Note

Week 1 covers the idea of an internal model of the environment, model-free versus model-based RL, historical roots, and the V-M-C design of the 2018 World Models paper.

Week 2 covers VAEs and the ELBO, linear-Gaussian state-space models and the Kalman filter, deep state-space models, and the recurrent state-space model (RSSM).

Week 3 covers a short RL primer (MDPs, returns, Bellman equations, actor-critic), then learning one-step dynamics models and using them to plan or generate synthetic data: ensembles, MPC with CEM, and short model rollouts (PETS, MBPO).

Week 4 covers training an actor and critic purely on imagined latent trajectories, from DreamerV1 to DreamerV3.

Week 5 covers value-equivalent models that predict only what decisions need, Monte Carlo tree search over a learned model, and latent MPC with a learned value function.

Week 6 covers the bridge to the generative half of the course: discrete image tokenizers (VQ-VAE), autoregressive Transformers over tokens and denoising diffusion, with IRIS and DIAMOND as world models built from them.

Week 7 covers joint-embedding predictive architectures that predict embeddings instead of pixels, from I-JEPA and V-JEPA to action-conditioned planning with V-JEPA 2 and DINO-WM.

Week 8 covers action- and text-conditioned video models as general-purpose simulators, planning as video generation, and navigation world models.

Week 9 covers world models you can play: latent actions from unlabelled video (Genie) and real-time neural game engines (GameNGen, DIAMOND CS:GO, Oasis).

Week 10 covers pretraining large world models on huge video corpora and post-training them for specific embodiments, with NVIDIA Cosmos as the case study.

Week 11 covers taking world models off the simulator: real-robot learning in hours, generative driving simulators and controllable driving world models.

Week 12 covers testing whether generative models learn physical laws, language models as world models for planning, open problems, and course wrap-up.
