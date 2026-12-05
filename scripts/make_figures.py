"""Generate the SVG figures used in the notes. Run: python scripts/make_figures.py"""
from svgfig import Fig


def week1():
    f = Fig("w1-loop", 780, 300, "Acting in the world and imagining with a world model",
            "The agent sends an action to the environment and receives an observation and reward. "
            "The same agent can instead send a candidate action to its world model, which returns a "
            "predicted next state and reward without touching the environment.")
    f.box(300, 110, 160, 80, ["Agent", "policy or planner"], "teal")
    f.box(560, 110, 170, 80, ["Environment", "true P(s'|s,a)"], "blue")
    f.box(30, 110, 170, 80, ["World model", "learned p_θ(s'|s,a)"], "orange")
    f.arrow(460, 135, 560, 135, "blue", "a_t", ly=125)
    f.arrow(560, 168, 460, 168, "blue", "o_{t+1}, r_t", ly=190)
    f.arrow(300, 135, 200, 135, "orange", "candidate a", ly=125)
    f.arrow(200, 168, 300, 168, "orange", "predicted ŝ', r̂", ly=190)
    f.text(645, 70, "acting: costs real time and risk", 15, colour="#2563eb")
    f.text(125, 70, "imagining: costs computation only", 15, colour="#c2410c")
    f.text(380, 260, "A model-based agent can ask \"what happens if I do a?\" before acting.", 15)
    f.save()

    f = Fig("w1-vmc", 760, 330, "Representation, prediction and decision as separate modules",
            "An observation is compressed by the vision module V into a latent z_t. The memory "
            "module M takes z_t, the action and its recurrent state h_t and predicts a distribution "
            "over z_{t+1}. The controller C maps z_t and h_t to an action. Only C is trained with reward.")
    f.box(30, 40, 150, 70, ["observation o_t", "96 × 96 image"], "blue")
    f.box(250, 40, 170, 70, ["V: compress", "image → z_t"], "teal")
    f.box(250, 170, 170, 80, ["M: predict", "p(z_{t+1} | z_t, a_t, h_t)"], "teal")
    f.box(540, 105, 180, 80, ["C: decide", "a_t = W[z_t; h_t] + b"], "orange")
    f.arrow(180, 75, 250, 75, "blue")
    f.arrow(335, 110, 335, 170, "teal", "z_t", lx=355, ly=145, anchor="start")
    f.arrow(420, 75, 540, 125, "teal", "z_t", lx=480, ly=88)
    f.arrow(420, 210, 540, 165, "teal", "h_t", lx=480, ly=208)
    f.path("M 630 185 L 630 290 L 300 290 L 300 252", "orange")
    f.text(465, 312, "a_t is fed back to M", 14, colour="#c2410c")
    f.text(130, 205, "trained by prediction", 14, colour="#0f766e")
    f.text(130, 223, "(no reward)", 14, colour="#0f766e")
    f.text(630, 92, "trained on reward", 14, colour="#c2410c")
    f.text(335, 25, "trained by reconstruction (no reward)", 14, colour="#0f766e")
    f.save()



def week2():
    f = Fig("w2-rssm", 800, 360, "One step of a recurrent state-space model",
            "The deterministic state h_t is computed from h_{t-1}, z_{t-1} and a_{t-1}. From h_t alone "
            "the prior predicts z_t; from h_t and the observation o_t the posterior infers z_t. A KL term "
            "pulls the prior towards the posterior. The pair (h_t, z_t) feeds the decoder and reward head.")
    f.box(20, 140, 150, 70, ["h_{t-1}, z_{t-1}", "a_{t-1}"], "grey")
    f.box(230, 140, 150, 70, ["recurrent update", "h_t = f(h_{t-1}, z_{t-1}, a_{t-1})"], "teal", size=15)
    f.arrow(170, 175, 230, 175, "grey")
    f.box(450, 40, 170, 70, ["prior", "p_θ(z_t | h_t)"], "teal")
    f.box(450, 240, 170, 70, ["posterior", "q_φ(z_t | h_t, o_t)"], "blue")
    f.box(640, 140, 150, 70, ["decoder, reward", "ô_t, r̂_t from (h_t, z_t)"], "teal", size=15)
    f.arrow(380, 160, 450, 85, "teal", "h_t", lx=400, ly=110)
    f.arrow(380, 190, 450, 265, "teal", "h_t", lx=400, ly=250)
    f.box(470, 320, 130, 34, "observation o_t", "blue", size=14)
    f.arrow(535, 320, 535, 310, "blue")
    f.path("M 535 110 L 535 240", "purple", dashed=True, head=False)
    f.text(545, 180, "KL(q ‖ p)", 15, anchor="start", colour="#7c3aed")
    f.arrow(620, 265, 690, 210, "blue", "z_t (observing)", lx=700, ly=245, anchor="start")
    f.arrow(620, 85, 690, 140, "teal", "z_t (imagining)", lx=700, ly=105, anchor="start")
    f.save()



def week3():
    f = Fig("w3-branches", 800, 300, "Long rollouts from the start versus short rollouts branched from real states",
            "Top: a single long model rollout from the initial state drifts away from the real trajectory. "
            "Bottom: short model rollouts of two steps start from many real states and stay close to them.")
    f.text(20, 30, "one long model rollout from s_0", 16, anchor="start", weight="bold")
    xs = [60 + 110 * i for i in range(7)]
    for i, x in enumerate(xs):
        f.circle(x, 80, 14, "blue", f"s_{i}", 13)
        if i:
            f.arrow(xs[i - 1] + 14, 80, x - 14, 80, "blue")
    pts = [(60, 80), (170, 118), (280, 140), (390, 165), (500, 192), (610, 222), (720, 255)]
    for i in range(1, 7):
        f.arrow(pts[i - 1][0] + 8, pts[i - 1][1] + 8, pts[i][0] - 10, pts[i][1] - 4, "orange", dashed=True)
        f.circle(pts[i][0], pts[i][1], 9, "orange")
    f.text(700, 280, "the model's error grows with each step", 14, anchor="end", colour="#c2410c")
    f.save()

    f = Fig("w3-branches2", 800, 230, "Short rollouts branched from real states",
            "Model rollouts of two steps start from many states on the real trajectory, so every imagined "
            "state is at most two model steps from real data.")
    f.text(20, 30, "short model rollouts (k = 2) branched from real states", 16, anchor="start", weight="bold")
    for i, x in enumerate(xs):
        f.circle(x, 80, 14, "blue", f"s_{i}", 13)
        if i:
            f.arrow(xs[i - 1] + 14, 80, x - 14, 80, "blue")
    for x in xs[:-1]:
        f.arrow(x + 4, 94, x + 30, 130, "orange", dashed=True)
        f.circle(x + 36, 138, 8, "orange")
        f.arrow(x + 40, 146, x + 60, 176, "orange", dashed=True)
        f.circle(x + 64, 184, 8, "orange")
    f.text(780, 200, "blue: real transitions", 14, anchor="end", colour="#2563eb")
    f.text(780, 220, "orange: model transitions", 14, anchor="end", colour="#c2410c")
    f.save()

    f = Fig("w3-actor-critic", 800, 250, "An actor-critic agent",
            "The actor maps a state to an action. The environment returns a reward and next state. The critic "
            "computes the temporal-difference error, which updates the critic and scales the actor's update.")
    f.box(30, 90, 150, 70, ["state s_t"], "blue")
    f.box(250, 30, 170, 70, ["actor π_ψ(a | s)", "what to do"], "teal")
    f.box(250, 150, 170, 70, ["critic v_ξ(s)", "how good it is"], "teal")
    f.box(560, 30, 200, 70, ["environment", "returns r_t, s_{t+1}"], "blue")
    f.box(560, 150, 200, 70, ["TD error", "δ = r_t + γ v(s_{t+1}) − v(s_t)"], "purple", size=15)
    f.arrow(180, 110, 250, 70, "blue")
    f.arrow(180, 140, 250, 180, "blue")
    f.arrow(420, 65, 560, 65, "teal", "a_t")
    f.arrow(660, 100, 660, 150, "blue", "r_t, s_{t+1}", lx=670, ly=130, anchor="start")
    f.arrow(560, 185, 420, 185, "purple", "update critic", ly=205)
    f.path("M 560 170 L 470 120 L 420 95", "purple", dashed=True)
    f.text(335, 128, "δ scales the actor update", 14, colour="#7c3aed")
    f.save()



def week4():
    f = Fig("w4-loop", 800, 250, "The three processes of an agent that learns in imagination",
            "The agent acts in the environment and stores experience in a replay buffer; the world model "
            "is trained on replayed sequences; the actor and critic are trained on trajectories imagined "
            "by the world model; the improved actor is used to act.")
    f.box(20, 60, 220, 100, ["1. act", "run the actor in the real", "environment; store (o, a, r)"], "blue", size=16)
    f.box(290, 60, 220, 100, ["2. learn the model", "train encoder, dynamics,", "decoder, reward on replay"], "teal", size=16)
    f.box(560, 60, 220, 100, ["3. learn behaviour", "imagine H steps from", "posterior states; train actor, critic"], "orange", size=16)
    f.arrow(240, 110, 290, 110, "grey")
    f.arrow(510, 110, 560, 110, "grey")
    f.path("M 670 160 L 670 215 L 130 215 L 130 162", "orange")
    f.text(400, 238, "the improved actor collects the next real data", 14, colour="#c2410c")
    f.text(400, 35, "the three processes can run in parallel", 14, colour="#52606d")
    f.save()

    f = Fig("w4-imagine", 800, 300, "An imagined trajectory and its training signals",
            "From a latent state inferred from real data, the actor chooses actions and the prior predicts "
            "the next latent states. The reward head gives imagined rewards and the critic gives values; "
            "together they form lambda-returns that train the critic and the actor. No images are decoded.")
    xs = [80, 240, 400, 560, 720]
    labels = ["(h_0, z_0)", "(h_1, z_1)", "(h_2, z_2)", "…", "(h_H, z_H)"]
    for i, (x, lab) in enumerate(zip(xs, labels)):
        f.box(x - 50, 110, 100, 50, lab, "blue" if i == 0 else "teal", size=15)
        if i:
            f.arrow(xs[i - 1] + 50, 135, x - 50, 135, "teal", "a ~ π_ψ" if i < 4 else "", ly=122, size=13)
    f.text(20, 95, "from real data (posterior)", 14, anchor="start", colour="#2563eb")
    for x in xs[:-1]:
        f.arrow(x, 160, x, 200, "grey")
        f.text(x, 220, "r̂, v_ξ", 14)
    f.arrow(720, 160, 720, 200, "grey")
    f.text(720, 220, "v_ξ (bootstrap)", 14)
    f.box(160, 240, 480, 46, ["λ-returns: targets for the critic and the signal for the actor"], "purple", size=15)
    f.text(400, 60, "imagined with the prior: no observations, no decoded images", 15, colour="#0f766e")
    f.save()



def week5():
    f = Fig("w5-mcts", 900, 380, "One simulation of tree search over a learned model",
            "Selection follows the pUCT rule from the root to a leaf. Expansion calls the learned dynamics "
            "once to get a reward and next latent, and the prediction head to get a prior and a value. "
            "Backup propagates the return back to the root, updating visit counts and mean values.")
    f.circle(400, 50, 26, "blue", "z^0", 15)
    kids = [(220, 150), (400, 150), (580, 150)]
    for i, (x, y) in enumerate(kids):
        f.circle(x, y, 22, "teal", "z'", 14)
        f.arrow(400 + (x - 400) * 0.12, 74, x - (x - 400) * 0.08, y - 22, "orange" if i == 1 else "grey")
    f.circle(330, 250, 22, "teal", "z''", 14)
    f.arrow(395, 172, 340, 228, "orange")
    f.circle(470, 250, 22, "orange", "new", 13)
    f.arrow(405, 172, 462, 228, "orange", dashed=True)
    f.text(470, 300, "2. expansion: (r̂, z'') = d_θ(z', a), then (ρ, v) from z''", 14, colour="#c2410c")
    f.text(470, 320, "the value v replaces a rollout to the end of the episode", 14, colour="#c2410c")
    f.text(30, 60, "1. selection", 15, anchor="start", weight="bold", colour="#c2410c")
    f.text(30, 82, "argmax  Q̄ + c ρ √ΣN / (1 + N)", 14, anchor="start")
    f.path("M 492 244 C 720 250, 700 40, 428 46", "purple", dashed=True)
    f.text(700, 130, "3. backup: G = r̂ + γ G", 14, anchor="start", colour="#7c3aed")
    f.text(700, 150, "update N and Q̄ on the path", 14, anchor="start", colour="#7c3aed")
    f.text(30, 360, "Each simulation calls the learned model once; no observation is reconstructed.", 14, anchor="start")
    f.save()



def week6():
    f = Fig("w6-tokens", 860, 230, "Frames and actions as one token sequence",
            "Each frame is quantised into a grid of tokens; the tokens of each frame are followed by an "
            "action token. An autoregressive model predicts each token from all earlier tokens, so a "
            "frame of 16 tokens takes 16 sequential predictions.")
    x = 20
    pos = {}
    for frame in range(2):
        for i in range(5):
            lab = f"z_{{{frame},{i + 1}}}" if i < 3 else ("…" if i == 3 else f"z_{{{frame},16}}")
            f.box(x, 70, 62, 44, lab, "teal", size=14)
            pos[(frame, i)] = x
            x += 68
        f.box(x, 70, 62, 44, f"a_{frame}", "orange", size=15)
        x += 82
    f.text(180, 50, "tokens of frame 0", 15, colour="#0f766e")
    f.text(620, 50, "tokens of frame 1", 15, colour="#0f766e")
    end = pos[(1, 0)] + 62
    f.path(f"M 20 130 L 20 140 L {end} 140 L {end} 130", "purple", head=False, width=2)
    tgt = pos[(1, 1)] + 31
    f.path(f"M {(20 + end) / 2} 140 L {(20 + end) / 2} 165 L {tgt} 165 L {tgt} 118", "purple")
    f.text((20 + end) / 2, 190, "the next token z_{1,2} is predicted from every earlier token and action", 14, colour="#7c3aed")
    f.text((20 + end) / 2, 210, "(causal attention); a 16-token frame takes 16 sequential predictions", 14, colour="#7c3aed")
    f.save()

    f = Fig("w6-diffusion", 820, 230, "Forward noising and learned reverse denoising",
            "The forward process adds Gaussian noise step by step until the data becomes pure noise. "
            "The learned reverse process starts from noise and removes a little predicted noise at each step.")
    labels = ["x_0 (data)", "x_1", "x_n", "x_{N-1}", "x_N (noise)"]
    xs = [70, 230, 410, 590, 750]
    for i, (x, lab) in enumerate(zip(xs, labels)):
        f.box(x - 60, 90, 120, 50, lab, "blue" if i == 0 else ("grey" if i == 4 else "teal"), size=15)
    for i in range(4):
        f.arrow(xs[i] + 60, 100, xs[i + 1] - 60, 100, "blue")
        f.arrow(xs[i + 1] - 60, 130, xs[i] + 60, 130, "orange")
    f.text(410, 70, "forward q(x_n | x_{n-1}): add a little noise (fixed, no learning)", 15, colour="#2563eb")
    f.text(410, 170, "reverse: predict the noise in x_n with a network, remove part of it", 15, colour="#c2410c")
    f.text(410, 195, "generation runs the reverse chain from pure noise; each step is one network call", 14)
    f.save()


def week7():
    f = Fig("w7-jepa", 880, 330, "Predicting pixels versus predicting embeddings",
            "Left: a generative model encodes the context and predicts the target's pixels, so the loss "
            "is measured in pixel space. Right: a joint-embedding predictive model encodes the context, "
            "predicts the target's embedding, and compares it with the embedding produced by a slowly "
            "updated target encoder that receives no gradient.")
    f.text(210, 30, "Generative: predict pixels", 16, colour="#1f2937")
    f.box(20, 60, 150, 44, "context x_c", "blue", size=15)
    f.box(20, 150, 150, 44, "encoder", "teal", size=15)
    f.box(20, 240, 150, 44, "decoder", "teal", size=15)
    f.arrow(95, 104, 95, 150, "grey")
    f.arrow(95, 194, 95, 240, "grey")
    f.box(250, 240, 150, 44, "target x_t", "blue", size=15)
    f.arrow(170, 262, 250, 262, "purple", label="pixel loss", lx=210, ly=250)
    f.text(210, 310, "must predict every detail, even unpredictable ones", 14, colour="#6b7280")
    f.path("M 440 40 L 440 300", "grey", head=False, width=1, dashed=True)
    f.text(660, 30, "Joint-embedding: predict embeddings", 16, colour="#1f2937")
    f.box(470, 60, 150, 44, "context x_c", "blue", size=15)
    f.box(470, 150, 150, 44, "encoder e_φ", "teal", size=15)
    f.box(470, 240, 150, 44, "predictor g_θ", "teal", size=15)
    f.arrow(545, 104, 545, 150, "grey")
    f.arrow(545, 194, 545, 240, "grey", label="z_c", lx=560, ly=222, anchor="start")
    f.box(710, 60, 150, 44, "target x_t", "blue", size=15)
    f.box(710, 150, 150, 44, "target encoder", "purple", size=15)
    f.arrow(785, 104, 785, 150, "grey")
    f.arrow(785, 194, 785, 240, "grey", label="no gradient", lx=775, ly=222, anchor="end")
    f.box(710, 240, 150, 44, "z̄_t", "grey", size=15)
    f.arrow(620, 262, 710, 262, "purple", label="loss", lx=665, ly=250)
    f.path("M 620 172 L 710 172", "orange", dashed=True)
    f.text(665, 140, "EMA copy", 13, colour="#c2410c")
    f.text(665, 310, "the target encoder can drop what cannot be predicted", 14, colour="#6b7280")
    f.save()

    f = Fig("w7-plan", 860, 250, "Planning towards a goal embedding",
            "The current frame and a goal image are encoded with the frozen encoder. For each candidate "
            "action sequence the action-conditioned predictor rolls the embedding forward; the candidate "
            "whose final embedding is closest to the goal embedding is refined by CEM, and its first "
            "action is executed before replanning.")
    f.box(20, 40, 120, 44, "frame o_t", "blue", size=15)
    f.box(20, 150, 120, 44, "goal image", "blue", size=15)
    f.box(175, 40, 90, 44, "e_φ", "teal", size=15)
    f.box(175, 150, 90, 44, "e_φ", "teal", size=15)
    f.arrow(140, 62, 175, 62, "grey")
    f.arrow(140, 172, 175, 172, "grey")
    xs = [310, 450, 590]
    labs = ["ẑ_{t+1}", "ẑ_{t+2}", "ẑ_{t+H}"]
    acts = ["a_t", "a_{t+1}", "…"]
    starts = [265, 400, 540]
    for x, lab, a, x0 in zip(xs, labs, acts, starts):
        f.box(x, 40, 90, 44, lab, "teal", size=15)
        f.arrow(x0, 62, x, 62, "orange", label=a, lx=(x0 + x) / 2, ly=50)
    f.text(450, 112, "each orange arrow is one step of the predictor g_θ given the next action", 13, colour="#c2410c")
    f.box(590, 150, 90, 44, "z_g", "grey", size=15)
    f.arrow(265, 172, 590, 172, "grey")
    f.box(710, 95, 140, 44, "‖ẑ_{t+H} − z_g‖", "purple", size=14)
    f.text(780, 160, "energy", 13, colour="#7c3aed")
    f.arrow(680, 62, 710, 105, "purple")
    f.arrow(680, 172, 710, 130, "purple")
    f.text(430, 230, "CEM searches over a_{t:t+H}; execute the first action of the best plan, then replan", 14, colour="#7c3aed")
    f.save()


def week8():
    f = Fig("w8-uses", 900, 330, "Three ways to use an action-conditioned video model",
            "Left: as a simulator in which a policy acts and learns. Middle: as a planner that generates "
            "a video of the task being done, from which an inverse dynamics model recovers the actions. "
            "Right: as a scorer that imagines the outcome of candidate action sequences, as in MPC.")
    cols = [(20, "1. Simulator"), (320, "2. Video plan"), (620, "3. Scorer of plans")]
    for x, t in cols:
        f.text(x + 130, 30, t, 16, colour="#1f2937")
    # simulator
    f.box(40, 60, 220, 44, "policy π_ψ", "orange", size=15)
    f.box(40, 170, 220, 44, "video model", "teal", size=15)
    f.arrow(110, 104, 110, 170, "grey", label="action", lx=100, ly=140, anchor="end")
    f.arrow(190, 170, 190, 104, "grey", label="next frames", lx=200, ly=140, anchor="start")
    f.text(150, 250, "the policy learns from", 14, colour="#6b7280")
    f.text(150, 270, "generated experience", 14, colour="#6b7280")
    # video plan
    f.box(340, 60, 220, 44, "frame + text goal", "blue", size=15)
    f.box(340, 140, 220, 44, "video model", "teal", size=15)
    f.box(340, 220, 220, 44, "inverse dynamics", "purple", size=15)
    f.arrow(450, 104, 450, 140, "grey")
    f.arrow(450, 184, 450, 220, "grey", label="frames x_1 … x_H", lx=460, ly=206, anchor="start")
    f.arrow(450, 264, 450, 300, "grey", label="actions", lx=460, ly=290, anchor="start")
    # scorer
    f.box(640, 60, 220, 44, "candidate actions", "orange", size=15)
    f.box(640, 140, 220, 44, "video model", "teal", size=15)
    f.box(640, 220, 220, 44, "score against goal", "purple", size=15)
    f.arrow(750, 104, 750, 140, "grey")
    f.arrow(750, 184, 750, 220, "grey", label="imagined frames", lx=760, ly=206, anchor="start")
    f.arrow(750, 264, 750, 300, "grey", label="best first action", lx=760, ly=290, anchor="start")
    f.save()


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or [n for n in dir() if n.startswith("week")]:
        globals()[name]()
