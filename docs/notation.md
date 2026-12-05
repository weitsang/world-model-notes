# Notation

The same symbols are used for the same quantities in every week. A symbol that is needed only
inside one week is defined where it is first used and is not reused elsewhere for a different
quantity.

## Environment and agent

| Symbol | Meaning | First used |
| --- | --- | --- |
| \(t\) | environment time step | Week 1 |
| \(s_t\) | true environment state | Week 1 |
| \(o_t\) | observation (an image, a frame or a sensor vector) | Week 1 |
| \(a_t\) | action | Week 1 |
| \(r_t\) | reward | Week 1 |
| \(P(s' \mid s, a)\) | true transition distribution of the environment | Week 1 |
| \(R(s, a)\) | expected immediate reward | Week 1 |
| \(\gamma\) | discount factor, \(0 \le \gamma < 1\) | Week 1 |
| \(\pi(a \mid s)\) | policy | Week 1 |
| \(G_t\) | discounted return from time \(t\) | Week 1 |
| \(J(\pi)\) | expected return of policy \(\pi\) | Week 1 |
| \(V^\pi(s)\), \(Q^\pi(s, a)\) | state value and action value of \(\pi\) | Week 3 |
| \(H\) | planning or imagination horizon | Week 1 |

## Learned models

| Symbol | Meaning | First used |
| --- | --- | --- |
| \(\hat P\), \(p_\theta\) | learned transition model (a world model) with parameters \(\theta\) | Week 1 |
| \(\hat r_\theta\) | learned reward model | Week 1 |
| \(z_t\) | learned latent state (stochastic, or the only latent in models without a recurrent path) | Week 1 |
| \(h_t\) | deterministic recurrent state | Week 1 |
| \(q_\phi\) | approximate posterior (inference network) with parameters \(\phi\) | Week 2 |
| \(e_\phi\) | deterministic encoder from observations to latents | Week 5 |
| \(d_\theta\) | deterministic latent dynamics function | Week 5 |
| \(\pi_\psi\) | policy (actor) with parameters \(\psi\) | Week 3 |
| \(v_\xi\) | learned state-value function (critic) with parameters \(\xi\) | Week 3 |
| \(\operatorname{sg}(\cdot)\) | stop-gradient: the argument is treated as a constant when differentiating | Week 4 |
| \(\mathrm{KL}(q \,\|\, p)\) | Kullback-Leibler divergence | Week 2 |
| \(\mathcal{D}\) | dataset or replay buffer of real experience | Week 3 |
| \(E\) | number of members in an ensemble of models | Week 3 |

## Generative models

| Symbol | Meaning | First used |
| --- | --- | --- |
| \(x\) | a generic data sample (an image or a clip) in a generative model | Week 6 |
| \(\mathcal{C}\) | codebook of a vector quantiser; \(\lvert\mathcal{C}\rvert\) is its size | Week 6 |
| \(n\), \(N\) | diffusion noise step and number of noise steps (kept distinct from time \(t\)) | Week 6 |
| \(\beta_n\), \(\alpha_n\), \(\bar\alpha_n\) | diffusion noise schedule | Week 6 |
| \(\epsilon\) | standard Gaussian noise | Week 2 |
| \(c\) | conditioning input of a generative model (past frames, an action, text) | Week 8 |
| \(\omega\) | classifier-free guidance weight | Week 8 |
| \(\kappa\) | momentum of an exponential moving average | Week 7 |

## Conventions

- A hat marks a model's prediction or estimate: \(\hat o_{t+1}\), \(\hat J(\pi)\).
- Bold lower-case letters are vectors when the distinction matters; matrices are upper-case.
- \(\mathcal{N}(\mu, \Sigma)\) is a Gaussian with mean \(\mu\) and covariance \(\Sigma\).
