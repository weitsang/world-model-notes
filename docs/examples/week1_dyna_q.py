"""Dyna-Q on a small maze: how planning steps with a learned model save real experience.

Runnable: python week1_dyna_q.py   (needs only NumPy)
The maze is the 6 x 9 grid of Sutton and Barto, Example 8.1. Reward is 1 on reaching the goal
and 0 otherwise. The learned model is a table that stores the last observed outcome of each
(state, action) pair, which is exact because the maze is deterministic.
"""
import numpy as np

ROWS, COLS = 6, 9
WALLS = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
START, GOAL = (2, 0), (0, 8)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right


def step(state, action):
    r, c = state[0] + MOVES[action][0], state[1] + MOVES[action][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in WALLS:
        r, c = state                                  # bumping into a wall: stay put
    return (r, c), float((r, c) == GOAL)


def run(planning_steps, episodes=50, seed=0, alpha=0.1, gamma=0.95, eps=0.1):
    rng = np.random.default_rng(seed)
    Q = np.zeros((ROWS, COLS, 4))
    model = {}                                        # (state, action) -> (reward, next state)
    lengths = []
    for _ in range(episodes):
        s, n = START, 0
        while s != GOAL:
            if rng.random() < eps:
                a = int(rng.integers(4))
            else:                                     # greedy, ties broken at random
                best = np.flatnonzero(Q[s] == Q[s].max())
                a = int(rng.choice(best))
            s2, r = step(s, a)                        # 1. act in the real maze
            Q[s][a] += alpha * (r + gamma * Q[s2].max() - Q[s][a])   # 2a. direct update
            model[(s, a)] = (r, s2)                   # 2b. model learning
            keys = list(model)
            for _ in range(planning_steps):           # 3. planning with the model
                ps, pa = keys[rng.integers(len(keys))]
                pr, ps2 = model[(ps, pa)]
                Q[ps][pa] += alpha * (pr + gamma * Q[ps2].max() - Q[ps][pa])
            s, n = s2, n + 1
        lengths.append(n)
    return np.array(lengths)


if __name__ == "__main__":
    print("planning steps | steps in episode 2 | total real steps over 50 episodes")
    for k in (0, 5, 50):
        runs = np.array([run(k, seed=seed) for seed in range(20)])   # 20 independent runs
        print(f"{k:14d} | {runs[:, 1].mean():18.0f} | {runs.sum(axis=1).mean():10.0f}")
