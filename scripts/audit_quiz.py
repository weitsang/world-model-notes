"""Audit the quiz MCQs in docs/week-*.md for test-wise cues.

Checks, per the analytical-MCQ skill:
  * each question has four options A-D and one answer letter;
  * correct-answer positions are balanced (per week and overall) with no run longer than two;
  * the correct option is not the longest option in its item;
  * option lengths within an item are close (max/min character ratio);
  * absolutist words are not concentrated in distractors or in correct answers.

Usage: python scripts/audit_quiz.py [--strict]
With --strict the script exits non-zero when any check fails.
"""

import re
import sys
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
ABSOLUTES = r"\b(always|never|only|must|guarantee[sd]?|cannot|every|all|permanently|automatically|impossible|entirely|completely)\b"
MAX_RATIO = 1.6  # longest option / shortest option, in characters


def plain(text):
    """Option text as a student sees it: drop TeX commands and markup."""
    text = re.sub(r"\\\(|\\\)", "", text)
    text = re.sub(r"\\[a-zA-Z]+", "x", text)
    text = re.sub(r"[`*_{}]", "", text)
    return text.strip()


def parse(path):
    lines = path.read_text().splitlines()
    items, cur = [], None
    for i, line in enumerate(lines):
        m = re.match(r"\*\*Q(\d+)\.\*\*", line)
        if m:
            cur = {"q": int(m.group(1)), "opts": {}, "ans": None, "line": i + 1}
            items.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"- ([A-D])\. (.*)", line)
        if m and cur["ans"] is None:
            cur["opts"][m.group(1)] = m.group(2)
            continue
        m = re.match(r"\s+\*\*([A-D])\.\*\*", line)
        if m and cur["ans"] is None:
            cur["ans"] = m.group(1)
    return items


def main():
    strict = "--strict" in sys.argv
    problems = []
    total_pos = Counter()
    longest_correct = 0
    rank_counts = Counter()
    abs_correct = abs_wrong = 0
    n_items = 0
    for week in range(1, 13):
        path = DOCS / f"week-{week}.md"
        items = parse(path)
        n_items += len(items)
        if len(items) != 10:
            problems.append(f"week {week}: {len(items)} questions, expected 10")
        seq = "".join(it["ans"] or "?" for it in items)
        pos = Counter(seq)
        total_pos.update(pos)
        if max(pos.values()) - min(pos.get(c, 0) for c in "ABCD") > 1:
            problems.append(f"week {week}: unbalanced positions {dict(sorted(pos.items()))}")
        if re.search(r"(.)\1\1", seq):
            problems.append(f"week {week}: run of three identical answers in {seq}")
        for it in items:
            tag = f"week {week} Q{it['q']}"
            if sorted(it["opts"]) != list("ABCD") or it["ans"] is None:
                problems.append(f"{tag}: malformed (options {sorted(it['opts'])}, answer {it['ans']})")
                continue
            lens = {k: len(plain(v)) for k, v in it["opts"].items()}
            correct = lens[it["ans"]]
            others = [v for k, v in lens.items() if k != it["ans"]]
            rank = 1 + sum(v > correct for v in others)
            rank_counts[rank] += 1
            if correct > max(others):
                longest_correct += 1
                problems.append(f"{tag}: correct option {it['ans']} is the longest ({lens})")
            ratio = max(lens.values()) / min(lens.values())
            if ratio > MAX_RATIO:
                problems.append(f"{tag}: option lengths too uneven, ratio {ratio:.2f} ({lens})")
            for k, v in it["opts"].items():
                n = len(re.findall(ABSOLUTES, v, re.I))
                if k == it["ans"]:
                    abs_correct += n
                else:
                    abs_wrong += n
        print(f"week {week:2d}: {seq}")
    print(f"\nquestions: {n_items}")
    print(f"answer positions overall: {dict(sorted(total_pos.items()))}")
    print(f"correct option is strictly the longest: {longest_correct} of {n_items}")
    print(f"length rank of the correct option (1 = longest): {dict(sorted(rank_counts.items()))}")
    print(f"absolutist words: {abs_correct} in correct options, {abs_wrong} in distractors "
          f"(per option: {abs_correct / max(n_items, 1):.2f} vs {abs_wrong / max(3 * n_items, 1):.2f})")
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  " + p)
    if strict and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
