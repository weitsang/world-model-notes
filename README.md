# World Models

This is a Zensical documentation site for a 12-week undergraduate course on world models
(one 1.5-hour lecture per week).

## Local setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Preview

```bash
.venv/bin/zensical serve
```

Open <http://localhost:8000>.

## Build

```bash
.venv/bin/zensical build
```

The static site is generated in `site/`. Pushing to `main` deploys it to GitHub Pages through
`.github/workflows/deploy-site.yml` (enable Pages with the "GitHub Actions" source first).

## Content

- `docs/index.md`: home page
- `docs/week-1.md`: Week 1, What Is a World Model?
- `docs/week-2.md`: Week 2, Probabilistic Foundations: Latent Variable and State-Space Models
- `docs/week-3.md`: Week 3, RL Primer and Learning Dynamics Models for Control
- `docs/week-4.md`: Week 4, Learning Behaviours in Imagination: The Dreamer Family
- `docs/week-5.md`: Week 5, Planning with Learned Models: MuZero and TD-MPC
- `docs/week-6.md`: Week 6, The Generative Toolkit: Tokenizers, Transformers and Diffusion
- `docs/week-7.md`: Week 7, Predicting in Representation Space: JEPA
- `docs/week-8.md`: Week 8, Video Generation as World Simulation
- `docs/week-9.md`: Week 9, Interactive Generated Environments: Playable World Models
- `docs/week-10.md`: Week 10, World Foundation Models for Physical AI
- `docs/week-11.md`: Week 11, World Models in Robotics and Autonomous Driving
- `docs/week-12.md`: Week 12, Do World Models Understand the World? Evaluation and Open Problems
