"""Automatic-processing controls: local copying or fixed associations, with no integration needed."""

from __future__ import annotations

from cognilens.benchmarks.base import TaskTemplate
from cognilens.benchmarks.integration import COLORS

SEQUENCES = [("Monday, Tuesday, Wednesday,", "Thursday"), ("January, February, March,", "April"),
             ("one, two, three,", "four"), ("first, second, third,", "fourth"), ("spring, summer, autumn,", "winter")]
PAIRS = [("hot and", "cold"), ("up and", "down"), ("black and", "white"), ("day and", "night"), ("left and", "right")]


def association(pool, wording: str):
    def make(rng):
        (cue, answer), (other, other_answer) = rng.sample(pool, 2)
        return {"prompt": wording.format(cue), "expected_answer": answer, "target_information": cue,
                "distractor_information": "", "difficulty": "easy", "counterpart_prompt": wording.format(other),
                "counterpart_answer": other_answer}
    return make


def copying(rng):
    c, d = rng.sample(COLORS, 2)
    return {"prompt": f"{c} {c} {c} {c} {c}", "expected_answer": c, "target_information": c,
            "distractor_information": "", "difficulty": "easy",
            "counterpart_prompt": f"{d} {d} {d} {d} {d}", "counterpart_answer": d}


TEMPLATES = [
    TaskTemplate("automatic_control", "sequence", "train", association(SEQUENCES, "{}")),
    TaskTemplate("automatic_control", "copying", "validation", copying),
    TaskTemplate("automatic_control", "word_pair", "test", association(PAIRS, "The opposites are {}")),
]
