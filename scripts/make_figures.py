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


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or [n for n in dir() if n.startswith("week")]:
        globals()[name]()
