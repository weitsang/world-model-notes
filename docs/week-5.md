# Week 5: Planning with Learned Models: MuZero and TD-MPC

## Learning objectives

By the end of this week, you should be able to:

- Explain the value-equivalence idea and why MuZero does not reconstruct observations.
- Walk through MCTS with learned dynamics: selection, expansion and backup.
- Contrast tree search (discrete actions) with MPPI and CEM planning in TD-MPC (continuous actions).


## Scope and prerequisites

Weeks 3 and 4; tree search at the level of a first AI course (minimax, game trees).


## Lecture plan (90 minutes)

| Time | Topic |
| ---: | --- |
| 15 min | Do we need to reconstruct pixels? Value equivalence |
| 25 min | MuZero: representation, dynamics and prediction functions with MCTS |
| 15 min | EfficientZero: sample-efficient MuZero |
| 25 min | TD-MPC and TD-MPC2: latent MPC with a learned value function |
| 10 min | Comparing Dreamer, MuZero and TD-MPC2 |


## Do we need to reconstruct pixels? Value equivalence

Every world model so far has been trained, at least partly, to **reconstruct observations**: the
VAE in Week 1, the RSSM decoder in Weeks 2 and 4. Reconstruction is a rich training signal, but it
forces the model to spend capacity on everything in the image. In an Atari game that includes the
background texture, the score font and decorative animations, none of which affect the best action.

The alternative is a model that predicts **only the quantities planning needs**: rewards, values and
good actions. Two models are **value-equivalent** if, for the policies and value functions we care
about, they produce the same Bellman backups as the real environment, even if their internal
states look nothing like the real state. A value-equivalent model can be "wrong" about pixels while
being exactly right for decision-making.

!!! example "Intuition"
    A chess master's mental model does not track the grain of the wooden board, the lighting or
    the exact position of a piece within its square. It tracks which squares are attacked and how
    good a position is. That is a value-equivalent model of chess.

The trade-off: dropping reconstruction removes a dense, reward-free training signal. When rewards
are sparse, a value-equivalent model may struggle to learn useful features at all. EfficientZero
and TD-MPC below both add a **self-supervised consistency loss** to recover some of that signal
without going back to pixels.


## MuZero: representation, dynamics and prediction functions with MCTS

MuZero (Schrittwieser et al., 2019) extends AlphaZero, which used Monte Carlo Tree Search (MCTS)
with a **known** simulator (the game rules), to a setting where the rules are **learned**. It
matched AlphaZero's superhuman performance in Go, chess and shogi without being given the rules,
and set a new state of the art on 57 Atari games.

### Three learned functions

| Function | Signature | Role |
| --- | --- | --- |
| Representation \(h_\theta\) | \(s^0 = h_\theta(o_1, \dots, o_t)\) | Encode recent observations into a hidden state |
| Dynamics \(g_\theta\) | \(r^k, s^k = g_\theta(s^{k-1}, a^k)\) | Predict reward and next hidden state for an action |
| Prediction \(f_\theta\) | \(\mathbf{p}^k, v^k = f_\theta(s^k)\) | Predict a policy prior and a value from a hidden state |

The hidden state \(s^k\) has **no** requirement to resemble the observation; there is no decoder.

### Training

From a real trajectory, MuZero encodes \(o_{\le t}\), then unrolls the dynamics for \(K = 5\) steps
using the **actions actually taken**. At each unrolled step \(k\) it matches three targets:

- the **observed reward** \(u_{t+k}\);
- a **value target** \(z_{t+k}\): an \(n\)-step bootstrapped return (or the final game outcome in
  board games);
- the **search policy** \(\pi_{t+k}\): the visit-count distribution MCTS produced when acting at that
  time.

\[
    \mathcal{L} = \sum_{k=0}^{K}
      \ell^r(u_{t+k}, r^k_t) + \ell^v(z_{t+k}, v^k_t) + \ell^p(\pi_{t+k}, \mathbf{p}^k_t) \;(+\ \text{weight decay}).
\]

Because the targets are reward, value and policy, the learned model is value-equivalent by
construction.

### MCTS over a learned model

At each real step MuZero builds a search tree whose nodes are hidden states. Each edge \((s, a)\)
stores a visit count \(N\), a mean value \(Q\), a prior \(P\) from \(f_\theta\), and a reward \(R\). One
**simulation** has three phases.

1. **Selection.** From the root, repeatedly pick the action maximising a pUCT score that trades off
   exploitation and exploration:
   \[
       a = \arg\max_a \left[ Q(s, a) + c \cdot P(s, a) \frac{\sqrt{\sum_b N(s, b)}}{1 + N(s, a)} \right].
   \]
   The second term is large for actions the prior likes but that have been visited rarely.
2. **Expansion.** At a leaf, call the dynamics \(g_\theta\) once to get \(r, s'\), and the prediction
   \(f_\theta\) to get the prior \(\mathbf{p}\) and value \(v\) for the new node. No rollout to the end
   of the game is needed: \(v\) replaces it.
3. **Backup.** Propagate the discounted return \(G = r + \gamma G_{\text{child}}\) back up the path,
   updating \(N\) and \(Q\) on every edge.

```text
           root s^0
          /    |    \          selection: follow max pUCT
       a=0   a=1   a=2
              |
            s^1 (via g)        expansion: g gives r, s'; f gives p, v
            /   \
         ...    leaf ──► v     backup: update Q, N along the path
```

After a fixed number of simulations (800 in the board games, 50 in Atari), the agent acts by
sampling from the root's visit counts. Those visit counts also become the policy target
\(\pi\) for training, so search improves the policy and the policy guides search: the same
"policy improvement by search" loop as AlphaZero.

!!! warning "Value equivalence cuts both ways"
    Because MuZero's hidden states are only trained through reward, value and policy, there is no
    guarantee that imagined states deep in the tree stay meaningful. The unroll length \(K\) used
    in training limits how far the dynamics function is trained to be accurate.


## EfficientZero: sample-efficient MuZero

MuZero was trained on billions of frames. Ye et al.'s **EfficientZero** (2021) asked whether a
MuZero-style agent could work on the **Atari 100k** benchmark: 100,000 agent steps, about two hours
of real-time gameplay per game. It reached 194.3% mean and 109.0% median human-normalised score,
the first super-human result at this data budget, and close to DQN's performance at 200 million
frames with about 500 times less data. Three additions made the difference:

1. **Self-supervised temporal consistency.** Train the predicted hidden state \(s^k\) to match the
   encoding of the real observation at time \(t+k\), using a SimSiam-style loss with a
   stop-gradient on the target branch. This restores a dense learning signal without
   reconstruction.
2. **Value prefix.** Predicting exactly *when* a reward arrives is hard. EfficientZero instead
   predicts the **cumulative** reward over the unrolled segment with an LSTM, which is more robust
   to timing errors.
3. **Model-based off-policy correction.** Value targets computed from old trajectories are stale.
   EfficientZero shortens the bootstrap horizon for older data and re-runs search with the current
   model to refresh the targets.


## TD-MPC and TD-MPC2: latent MPC with a learned value function

MCTS needs a small discrete action set to branch over. For **continuous** control (joint torques
of a robot) we return to MPC from Week 3, but with two lessons from MuZero: plan in a learned
latent space without reconstruction, and use a learned value function to see beyond the horizon.

### TD-MPC

Hansen, Wang and Su's **TD-MPC** (2022) learns a Task-Oriented Latent Dynamics (TOLD) model with
five components: an encoder \(z = h_\theta(s)\), latent dynamics \(z' = d_\theta(z, a)\), a reward
head \(R_\theta(z, a)\), a terminal action-value \(Q_\theta(z, a)\), and a policy prior
\(\pi_\theta(z)\). It is trained with three losses over short unrolled sequences:

- a **latent consistency** loss: predicted \(z'\) should match the encoding of the next real state
  (with a slowly updated target encoder);
- a **reward** loss;
- a **TD loss** for \(Q_\theta\), as in model-free actor-critic.

At decision time it plans with **MPPI** (model-predictive path integral), a close cousin of CEM
that refits the sampling distribution with a softmax-weighted average of all samples instead of a
hard top-\(K\). Each candidate action sequence of length \(H\) is scored as

\[
    \hat J(a_{t:t+H}) = \sum_{h=0}^{H-1} \gamma^h R_\theta(z_{t+h}, a_{t+h}) + \gamma^H Q_\theta(z_{t+H}, a_{t+H}).
\]

The **terminal value** \(Q_\theta\) is the key: the planner only looks \(H\) steps ahead (short
horizons are cheap and accurate), while \(Q_\theta\) summarises everything after. The policy prior
\(\pi_\theta\) contributes some of the candidate sequences, so planning starts from good guesses.

### TD-MPC2

**TD-MPC2** (Hansen, Su and Wang, 2023) scales the recipe. It made architectural changes for
robustness, including **SimNorm**, which normalises the latent by splitting it into groups and
applying a softmax to each (keeping latents bounded, like a soft version of the categoricals in
DreamerV2), discrete-regression (two-hot) reward and value heads as in DreamerV3, and an ensemble
of \(Q\)-functions. With a single set of hyperparameters it was evaluated on 104 online RL tasks
from 4 domains, and a single 317M-parameter agent was trained to perform 80 tasks across different
domains, robot embodiments and action spaces.


## Comparing Dreamer, MuZero and TD-MPC2

| | Dreamer (V3) | MuZero / EfficientZero | TD-MPC2 |
| --- | --- | --- | --- |
| Model trained to | Reconstruct observations + reward + continue | Predict reward, value, policy (+ consistency in EZ) | Latent consistency + reward + value |
| Decoder? | Yes | No | No |
| How actions are chosen | Actor network (trained in imagination) | MCTS over learned model at every step | MPPI over learned model at every step |
| Actions | Discrete or continuous | Discrete (search branches) | Continuous |
| Uses value beyond horizon | Critic in \(\lambda\)-returns | Leaf values in MCTS | Terminal \(Q\) in planning objective |
| Decision-time cost | Low | High | Medium |

A useful way to remember the landscape: **all three** combine a learned model with a learned value
function. They differ in whether the model reconstructs observations, and in whether the policy is
**amortised** (an actor network) or computed by **search** at decision time.


## Key equation

MuZero unrolls its model for \(K\) steps and trains on

\[
    \mathcal{L} = \sum_{k=0}^{K}
      \ell^r(u_{t+k}, r^k_t) + \ell^v(z_{t+k}, v^k_t) + \ell^p(\pi_{t+k}, \mathbf{p}^k_t),
\]

with no reconstruction term. TD-MPC scores a planned action sequence by

\[
    \hat J = \sum_{h=0}^{H-1} \gamma^h R_\theta(z_{t+h}, a_{t+h}) + \gamma^H Q_\theta(z_{t+H}, a_{t+H}).
\]


## Code sketch

```bash
pip install mctx       # JAX MCTS with MuZero-style search
pip install LightZero  # MuZero / EfficientZero family implementations
```

One MCTS simulation over a learned model, in outline:

```python
def simulate(root, model, c=1.25, gamma=0.997):
    node, path = root, [root]
    while node.expanded:                                   # 1. selection
        total = sum(ch.N for ch in node.children.values())
        a, node = max(node.children.items(),
                      key=lambda kv: kv[1].Q + c * kv[1].P * total ** 0.5 / (1 + kv[1].N))
        path.append(node)
    r, s = model.dynamics(node.parent.state, node.action)  # 2. expansion
    p, v = model.prediction(s)
    node.expand(state=s, reward=r, priors=p)
    G = v
    for n in reversed(path):                               # 3. backup
        n.N += 1
        n.Q += (G - n.Q) / n.N
        G = n.reward + gamma * G
```


## Open source tools

- [mctx](https://github.com/google-deepmind/mctx): JAX MCTS library with MuZero-style search.
- [LightZero](https://github.com/opendilab/LightZero): MuZero and EfficientZero family implementations ([arXiv:2310.08348](https://arxiv.org/abs/2310.08348)).
- [TD-MPC2](https://github.com/nicklashansen/tdmpc2): official code and checkpoints.


## Summary

- A value-equivalent model only needs to be right about what matters for decisions (rewards,
  values, policies), so it can skip reconstructing observations.
- MuZero learns representation, dynamics and prediction functions, trains them by unrolling on real
  trajectories against reward, value and search-policy targets, and plans with MCTS (pUCT
  selection, expansion with learned networks, value backup).
- EfficientZero adds a self-supervised consistency loss, value prefix and off-policy correction to
  reach super-human Atari 100k performance from about two hours of play.
- TD-MPC plans continuous actions with MPPI in a latent space trained by consistency, reward and TD
  losses, and uses a learned terminal value to look beyond a short horizon. TD-MPC2 scales this to
  a 317M-parameter multitask agent.
- Dreamer, MuZero and TD-MPC2 differ mainly in reconstruction (yes or no) and in amortised versus
  search-based action selection.


## Check your understanding

??? question "What is the main advantage of a value-equivalent model over a reconstructive one?"
    It spends capacity only on features relevant to reward, value and policy, rather than on every pixel.

??? question "Why does TD-MPC use a learned value function at the end of its planning horizon?"
    It lets a short planning horizon account for rewards beyond the horizon, keeping planning cheap while still being far-sighted.

??? question "Why can MuZero's MCTS stop at a leaf instead of simulating to the end of the game?"
    The prediction function supplies a value estimate \(v\) at the leaf, which stands in for the rest of the game.


## Quiz

Ten multiple-choice questions. Choose the single best answer, then expand the answer box to check.

**Q1.** What does it mean for a learned model to be value-equivalent to the real environment?

- A. Its hidden states can be decoded exactly into observations
- B. It produces the same value-relevant predictions (rewards, Bellman backups) as the real environment, even if its states differ
- C. It has the same number of parameters as the value function
- D. It predicts values but not rewards

??? success "Answer"
    **B.** Value equivalence concerns agreement on what matters for decisions, not on observations
    (A). MuZero predicts rewards too (D).

**Q2.** Which MuZero function maps a hidden state and action to a reward and next hidden state?

- A. The representation function \(h_\theta\)
- B. The prediction function \(f_\theta\)
- C. The dynamics function \(g_\theta\)
- D. The decoder

??? success "Answer"
    **C.** \(g_\theta\) is the learned transition. \(h_\theta\) encodes observations and \(f_\theta\)
    outputs policy and value. MuZero has no decoder (D).

**Q3.** What is the policy target used to train MuZero's prediction function?

- A. The MCTS visit-count distribution at the root when that action was chosen
- B. A uniform distribution over actions
- C. Actions from human expert games
- D. The greedy action under the reward model

??? success "Answer"
    **A.** Search produces an improved policy, which the network is trained to imitate; the network
    then guides future search. No human data is used (C).

**Q4.** In the pUCT selection rule, what does the term \(c \cdot P(s,a)\sqrt{\sum_b N(s,b)}/(1+N(s,a))\) encourage?

- A. Always picking the action with the highest observed reward
- B. Avoiding actions the prior network likes
- C. Ending the simulation early
- D. Exploring actions that the prior rates highly but that have been visited rarely

??? success "Answer"
    **D.** The bonus grows with the prior and shrinks as an action's own visit count rises,
    balancing exploration against the exploitation term \(Q(s,a)\).

**Q5.** When MuZero's search reaches a new leaf, how does it estimate the value of that leaf?

- A. By running random rollouts to the end of the game
- B. By using the value \(v\) output by the prediction function
- C. By decoding the hidden state to an image and asking a human
- D. By assuming the value is zero

??? success "Answer"
    **B.** As in AlphaZero, a learned value replaces rollouts, so each simulation needs only one
    call to the dynamics and prediction networks.

**Q6.** Which addition in EfficientZero most directly restores a dense training signal for the hidden states without reconstructing pixels?

- A. A larger number of MCTS simulations
- B. A self-supervised consistency loss between predicted hidden states and encodings of real future observations
- C. Removing the value head
- D. Training on 200 million frames

??? success "Answer"
    **B.** The SimSiam-style consistency loss supervises every unrolled step, even when rewards are
    sparse. More simulations (A) improve search but not representation learning, and EfficientZero's
    point was using far less data (D).

**Q7.** Why is MCTS a poor fit for a robot arm with 7 continuous joint torques?

- A. MCTS needs a reward function
- B. MCTS cannot use a learned model
- C. Tree search branches over a small discrete action set, which a continuous 7-D action space does not provide
- D. MCTS cannot use a value function

??? success "Answer"
    **C.** Continuous actions give infinitely many branches. (Variants such as Sampled MuZero
    sample actions to search over, but sampling-based MPC is the more common choice.) The other
    options are false: MCTS uses rewards, learned models and values.

**Q8.** In TD-MPC, what role does the terminal term \(\gamma^H Q_\theta(z_{t+H}, a_{t+H})\) play?

- A. It accounts for rewards beyond the planning horizon, so a short horizon can still be far-sighted
- B. It replaces the reward model inside the horizon
- C. It reconstructs the observation at time \(t+H\)
- D. It sets the exploration noise of MPPI

??? success "Answer"
    **A.** The learned value summarises the future after \(H\) steps, letting the planner keep \(H\)
    small for speed and accuracy.

**Q9.** How does MPPI differ from CEM when refitting the sampling distribution?

- A. MPPI uses gradients of the model; CEM does not
- B. MPPI only samples one action sequence
- C. MPPI requires discrete actions
- D. MPPI uses a softmax-weighted average of all samples by their scores; CEM refits to a hard top-\(K\) elite set

??? success "Answer"
    **D.** Both are sampling-based and gradient-free; MPPI uses soft weights instead of a hard
    cut-off.

**Q10.** Which statement about Dreamer, MuZero and TD-MPC2 is correct?

- A. Only Dreamer trains its world model to reconstruct observations; MuZero and TD-MPC2 do not
- B. All three choose actions with a search at every step
- C. None of them uses a learned value function
- D. MuZero is designed for continuous actions and TD-MPC2 for discrete actions

??? success "Answer"
    **A.** Dreamer has a decoder; the other two are decoder-free. Dreamer uses an amortised actor
    (B is false), all three use learned values (C), and MuZero targets discrete actions while
    TD-MPC2 targets continuous ones (D reverses them).


## Further reading

- [Schrittwieser et al. (2019), *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model* (MuZero)](https://arxiv.org/abs/1911.08265)
- [Ye et al. (2021), *Mastering Atari Games with Limited Data* (EfficientZero)](https://arxiv.org/abs/2111.00210)
- [Hansen, Wang and Su (2022), *Temporal Difference Learning for Model Predictive Control* (TD-MPC)](https://arxiv.org/abs/2203.04955)
- [Hansen, Su and Wang (2023), *TD-MPC2: Scalable, Robust World Models for Continuous Control*](https://arxiv.org/abs/2310.16828)
