"""Quiz (UC5): a JSON question bank scored by difficulty weight with a guessing correction.

    raw   = sum_i d_i * correct_i / sum_i d_i        d = 1 (easy), 2 (medium), 3 (hard); unanswered counts as wrong
    level = clip((raw - 0.25) / 0.75, 0, 1)          four options -> 25% expected from pure guessing

Not adaptive in v1. Extend by adding areas / questions to data/quiz.json.
"""
from __future__ import annotations

import json
from pathlib import Path

WEIGHTS = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
GUESS = 0.25


class Quiz:
    def __init__(self, path: str | Path):
        data = json.loads(Path(path).read_text())
        self.areas = data["areas"]
        self._q: dict[str, tuple[dict, dict]] = {}
        for a in self.areas:
            for q in a["questions"]:
                self._q[q["id"]] = (a, q)

    def public(self) -> list[dict]:
        """Question bank without the answers."""
        return [
            {
                "id": a["id"], "feature": a["feature"], "label": a["label"],
                "questions": [
                    {"id": q["id"], "difficulty": q["difficulty"], "text": q["text"], "options": q["options"]}
                    for q in a["questions"]
                ],
            }
            for a in self.areas
        ]

    def features(self) -> set[str]:
        return {a["feature"] for a in self.areas}

    def score(self, answers: dict[str, int]) -> list[dict]:
        """answers: question id -> chosen option index. Returns one row per area with >= 1 answered question."""
        for qid, choice in answers.items():
            if qid not in self._q:
                raise ValueError(f"unknown question: {qid!r}")
            n_opts = len(self._q[qid][1]["options"])
            if not (0 <= choice < n_opts):
                raise ValueError(f"option index out of range for {qid!r}")
        out = []
        for a in self.areas:
            answered = [q for q in a["questions"] if q["id"] in answers]
            if not answered:
                continue
            total = sum(WEIGHTS[q["difficulty"]] for q in a["questions"])
            got = sum(WEIGHTS[q["difficulty"]] for q in answered if answers[q["id"]] == q["answer"])
            raw = got / total
            level = min(1.0, max(0.0, (raw - GUESS) / (1 - GUESS)))
            out.append({"area": a["id"], "feature": a["feature"], "label": a["label"],
                        "answered": len(answered), "correct": sum(answers[q["id"]] == q["answer"] for q in answered),
                        "raw": raw, "level": level})
        return out
