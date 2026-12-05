# Course design

This page is for instructors. It states the intended outcomes first, then the evidence that
shows whether students reach them, and then the weekly teaching plan that prepares students for
that evidence.

## Audience and prerequisites

Senior undergraduates who have taken an introductory AI course and can use calculus, linear
algebra, and probability and statistics. No reinforcement learning course is assumed; Week 3
contains the reinforcement learning needed later. Students should be able to read and run short
Python programs that use NumPy.

## Course learning outcomes

By the end of the course, students should be able to:

| Code | Outcome | Bloom level |
| --- | --- | --- |
| CLO1 | **Formulate** a decision problem as a (partially observable) Markov decision process and identify which parts a world model must predict. | Apply |
| CLO2 | **Derive and implement** the training objective of a latent-variable or state-space world model, and explain the role of each term. | Apply, analyse |
| CLO3 | **Compare** the ways a learned model can be used for decisions (planning by search, training a policy in imagination, simulating data) and **justify** a choice for a stated constraint. | Analyse, evaluate |
| CLO4 | **Diagnose** failures of learned models: model exploitation, compounding error, collapse, drift, weak action following and poor out-of-distribution generalisation. | Analyse |
| CLO5 | **Explain** how tokenizers, autoregressive Transformers, diffusion models and joint-embedding predictors are combined into large world models, and **predict** the cost and fidelity consequences of each design choice. | Understand, analyse |
| CLO6 | **Design and critique** an evaluation of a world model that tests what a decision maker needs (action following, counterfactual consistency, downstream return, generalisation), not only visual realism. | Evaluate, create |

## Alignment of weeks, outcomes and evidence

| Week | Core concepts | Outcomes | Evidence of learning |
| --- | --- | --- | --- |
| 1. What Is a World Model? | transition models in an MDP; model-free versus model-based learning; separating representation, prediction and decision; exploitation of a learned model | CLO1, CLO3, CLO4 | Quiz 1; practice problem on a Dyna agent |
| 2. Latent State and Probabilistic Dynamics | evidence lower bound; filtering by prediction and correction; deterministic and stochastic latent paths | CLO2 | Quiz 2; Kalman-filter practice problem |
| 3. Learning Dynamics Models for Control | value functions and temporal-difference learning; uncertainty and ensembles; planning by sampling; compounding error and short rollouts | CLO1, CLO3, CLO4 | Quiz 3; MPC practice problem |
| 4. Learning Behaviour in Imagination | imagined rollouts and λ-returns; two gradients for the actor; losses that do not depend on the scale of the task | CLO2, CLO3 | Quiz 4; λ-return practice problem |
| 5. Predicting Only What Decisions Need | value equivalence; tree search over a learned model; latent planning with a terminal value | CLO3, CLO4 | Quiz 5; search practice problem |
| 6. Tokens, Transformers and Diffusion | vector quantisation; autoregressive sequence models; denoising diffusion; detail versus sampling cost | CLO5 | Quiz 6; diffusion practice problem |
| 7. Prediction in Representation Space | embedding prediction; collapse and asymmetric targets; masked prediction; planning towards goal embeddings | CLO4, CLO5 | Quiz 7; collapse practice problem |
| 8. Action-Conditioned Video Models as Simulators | conditioning and the counterfactual test; three uses of a video model in decision making; characteristic failures | CLO3, CLO4, CLO6 | Quiz 8; evaluation-design practice problem |
| 9. Playable World Models | latent actions from unlabelled video; exposure bias and noise augmentation; memory limits | CLO4, CLO5 | Quiz 9; drift practice problem |
| 10. Pretraining and Adapting Large World Models | data curation; spatio-temporal compression; diffusion versus autoregressive generation; post-training with new conditioning | CLO5, CLO6 | Quiz 10; post-training design problem |
| 11. World Models for Real Robots and Vehicles | the cost of real data; learning on hardware; controllable driving models; policy evaluation in a learned simulator | CLO3, CLO4, CLO6 | Quiz 11; policy-evaluation practice problem |
| 12. Evaluating What World Models Understand | kinds of generalisation; realism versus correctness; language models inside a planner | CLO4, CLO6 | Quiz 12; critique practice problem |

The weeks follow the agreed split: Weeks 1 to 5 build world models for reinforcement learning
agents, Week 6 introduces the generative tools, and Weeks 7 to 12 study representation-space and
generative world models and their evaluation.

## Assessment

The notes provide formative assessment; summative assessment is suggested below and can be
adapted.

- **Weekly quiz (formative).** Ten analytical multiple-choice questions at the end of each week.
  Each question applies a concept to a new situation, and each wrong option represents a specific
  misconception that the feedback names. Answer positions are balanced across A to D, and the
  correct option is never the longest option in its question
  (`python scripts/audit_quiz.py --strict` checks both).
- **Practice problems (formative).** One or two practical problems per week that require a
  decision, a justification and a check, not only a procedure. They use the runnable example of
  the week.
- **Suggested practical assignments (summative).** (1) After Week 3: train a model on logged
  transitions of a small control task, plan with it, and diagnose where planning fails.
  (2) After Week 7: compare a reconstruction-based and an embedding-prediction model on the same
  data, using a probe and a planning task.
- **Suggested project (summative).** Students choose a world model from Weeks 6 to 11, run an open
  implementation at small scale, and evaluate it with at least one test of action following or
  counterfactual consistency and one test of generalisation (CLO6).

A reasoning-aware rubric for the practical work:

| Component | Weight | What to look for |
| --- | ---: | --- |
| Problem interpretation | 20% | Identifies the decision the model must support and the constraints that matter |
| Method choice | 20% | Chooses a model and a way of using it that suit the constraints, and says why |
| Execution | 25% | Working code and correct use of the open source tool |
| Failure analysis | 15% | Finds at least one failure (exploitation, drift, collapse, out-of-distribution) and explains its mechanism |
| Validation | 10% | Tests that would distinguish a working model from a plausible-looking one |
| Trade-offs and limitations | 10% | States what the evaluation cannot show |

## Structure of a 90-minute lecture

Every week uses the same rhythm, so that students know what to expect and retrieval practice is
built in.

| Minutes | Activity | Purpose |
| ---: | --- | --- |
| 0–5 | Retrieval warm-up: the two "Before this week" questions, answered individually, then discussed | Retrieval practice; activates the previous week |
| 5–10 | Motivating problem and a prediction question (students commit to an answer) | Motivation; exposes misconceptions early |
| 10–75 | Three or four concept blocks of 15–20 minutes, each ending with a worked example and a think-pair-share question | Concept introduction, modelling, guided practice |
| 75–85 | Runnable example or instructor demo, with students predicting the output before it is shown | Transfer; links concepts to open source tools |
| 85–90 | Reflection: "which idea from today would change your answer to the opening prediction?"; assign the quiz and practice problem | Metacognition; independent practice |

## Weekly lecture plans

| Week | Concept blocks (minutes) | In-class activity |
| --- | --- | --- |
| 1 | Transition models and MDPs (20); model-free versus model-based, Dyna (20); separating representation, prediction and decision (20); exploitation of a learned model (5) | Predict how many real episodes Dyna-Q saves; run the Dyna-Q example |
| 2 | Latent-variable models and the ELBO (25); filtering: predict and correct (25); deterministic and stochastic latent paths (15) | Hand-compute one Kalman update; run the cart-tracking example |
| 3 | Reinforcement learning primer (20); model learning and uncertainty (15); planning by sampling (15); compounding error and short rollouts (15) | Predict open-loop error growth; run the CEM example |
| 4 | Imagined rollouts and λ-returns (25); two gradients for the actor (20); scale-robust losses (20) | Compute a λ-return by hand; compare targets in the example |
| 5 | Value equivalence (15); tree search over a learned model (30); latent planning with a terminal value (20) | Trace one search simulation on the board |
| 6 | Vector quantisation (15); autoregressive sequence models (15); diffusion (25); detail versus cost (10) | Run the one-dimensional diffusion sampler |
| 7 | Embedding versus pixel prediction (15); collapse and asymmetric targets (20); masked prediction (15); goal-directed planning in embedding space (15) | Predict which training variant collapses, then run it |
| 8 | Conditioning and the counterfactual test (20); three uses of a video model (25); failure modes (20) | Design probes for an open video model; guidance example |
| 9 | Latent actions (25); exposure bias and noise augmentation (25); memory (15) | Run the drift example with and without noise augmentation |
| 10 | Curation (15); compression and quantisation (20); diffusion versus autoregressive generation (15); post-training (15) | Size a tokenizer for a new robot; instructor demo of a video-to-world rollout |
| 11 | Data cost and three routes (15); learning on hardware (15); controllable driving models (15); evaluating policies in a learned model (20) | Run the policy-evaluation example; discuss a safety case |
| 12 | Generalisation (20); realism versus correctness (20); language models inside a planner (15); course synthesis (10) | Critique a published physics claim with the four-question checklist |

## Anticipated misconceptions

| Week | Misconception | Where the notes address it |
| --- | --- | --- |
| 1 | A more accurate one-step model always yields a better policy. | Exploitation of a learned model |
| 2 | The KL term in the ELBO only "regularises" and can be dropped. | The evidence lower bound; prior versus posterior |
| 3 | More data reduces all uncertainty. | Two kinds of uncertainty |
| 4 | Imagined rollouts should be as long as possible. | Imagined rollouts and λ-returns |
| 5 | A model must reconstruct observations to be useful for planning. | Value equivalence |
| 6 | Diffusion is slow because the network is large. | Detail versus sampling cost |
| 7 | Predicting embeddings is trivially easy, so it cannot teach anything. | Collapse and asymmetric targets |
| 8 | A realistic video model is a world model. | The counterfactual test |
| 9 | Drift is caused by a lack of model capacity. | Exposure bias |
| 10 | More compression is always better because generation is cheaper. | Spatio-temporal compression |
| 11 | A policy that performs well in a learned simulator is safe. | Evaluating policies in a learned model |
| 12 | Lower FVD means better physics. | Realism versus correctness |
