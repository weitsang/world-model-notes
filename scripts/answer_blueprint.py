"""Pre-allocate correct-answer positions for the 12 weekly quizzes (analytical-MCQ skill).

Each week gets 10 answers with letter counts 3,3,2,2 (which letters get 3 rotates so that the
course total is 30 per letter), no run of three identical letters, and no A-B-C-D cycle.
"""
import random

random.seed(2026)
LETTERS = "ABCD"
plan = []
for week in range(12):
    heavy = [LETTERS[(week * 2) % 4], LETTERS[(week * 2 + 1) % 4]]
    counts = {c: 3 if c in heavy else 2 for c in LETTERS}
    while True:
        seq = [c for c in LETTERS for _ in range(counts[c])]
        random.shuffle(seq)
        s = "".join(seq)
        if any(s[i] == s[i + 1] == s[i + 2] for i in range(8)):
            continue
        if any(s[i:i + 4] in ("ABCD", "DCBA") for i in range(7)):
            continue
        break
    plan.append(s)
    print(f"week {week + 1:2d}: {s}")
