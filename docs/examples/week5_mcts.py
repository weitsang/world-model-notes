"""Tree search over a model with a policy prior and a value function at the leaves.

Runnable: python week5_mcts.py   (needs only NumPy)
Toy task: walk along a line from 0 to the goal at 8. Actions move by +1, +2 or -1.
Each step costs 1; reaching the goal (or passing it) gives +10 and ends the episode.
The "learned" components are stand-ins: a dynamics function, a deliberately poor policy
prior that prefers +1, and a value estimate for leaves. The search uses pUCT selection,
expansion with one model call, and backup of the discounted return.
"""
import math
import numpy as np

GOAL, ACTIONS = 8, (+1, +2, -1)


def dynamics(x, a):                                    # returns (reward, next state, done)
    nx = x + ACTIONS[a]
    return (9.0, nx, True) if nx >= GOAL else (-1.0, nx, False)


def prior(x):                                          # poor prior: prefers +1
    return np.array([0.6, 0.2, 0.2])


def value(x, informative):                             # stand-in for a learned value
    return 10.0 - math.ceil((GOAL - x) / 2) if informative else 0.0


class Node:
    def __init__(self, x, p):
        self.x, self.p, self.done = x, p, False
        self.N = np.zeros(3); self.Q = np.zeros(3); self.R = np.zeros(3)
        self.children = {}


def simulate(root, informative, c=1.25, gamma=1.0):
    node, path = root, []
    while True:                                        # 1. selection
        total = node.N.sum()
        q = node.Q
        if node.N.max() > 0:                           # normalise visited values to [0, 1]
            seen = q[node.N > 0]
            lo, hi = seen.min(), seen.max()
            q = np.where(node.N > 0, (q - lo) / (hi - lo + 1e-9), 0.0)
        score = q + c * node.p * math.sqrt(total + 1) / (1 + node.N)
        a = int(np.argmax(score))
        path.append((node, a))
        if a not in node.children:
            break
        node = node.children[a]
        if node.done:
            break
    parent, a = path[-1]
    if a not in parent.children:                       # 2. expansion: one model call
        r, nx, done = dynamics(parent.x, a)
        child = Node(nx, prior(nx)); child.done = done
        parent.children[a], parent.R[a] = child, r
    child = parent.children[a]
    G = 0.0 if child.done else value(child.x, informative)
    for node, a in reversed(path):                     # 3. backup
        G = node.R[a] + gamma * G
        node.N[a] += 1
        node.Q[a] += (G - node.Q[a]) / node.N[a]


for informative in (True, False):
    label = "value estimate at leaves" if informative else "zero value at leaves"
    print(f"{label}: share of root visits for actions (+1, +2, -1)")
    for sims in (10, 50, 200):
        root = Node(0, prior(0))
        for _ in range(sims):
            simulate(root, informative)
        share = root.N / root.N.sum()
        print(f"   {sims:3d} simulations: {share.round(2)}")
