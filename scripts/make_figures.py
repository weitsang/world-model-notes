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


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or [n for n in dir() if n.startswith("week")]:
        globals()[name]()
