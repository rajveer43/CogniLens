"""Behavioural tests of uncertainty, error and conflict detection.

They score answers. They do not show that a model has access to its own states.
"""

from __future__ import annotations

from cognilens.benchmarks.base import TaskTemplate
from cognilens.benchmarks.integration import COLORS, OBJECTS


def yes_no(wording: str, difficulty: str):
    """True and false versions of one wording. ``CogniBench.create`` keeps the two answers balanced."""
    def make(rng):
        x, y = rng.sample(OBJECTS, 2)
        c, d = rng.sample(COLORS, 2)
        positive = rng.random() < 0.5

        def prompt(flag):
            return wording.format(x=x, y=y, c=c, d=c if flag else d, z=x if flag else y)
        return {"prompt": prompt(positive), "expected_answer": "yes" if positive else "no",
                "target_information": f"the {x} is {c}", "distractor_information": d, "difficulty": difficulty,
                "counterpart_prompt": prompt(not positive), "counterpart_answer": "no" if positive else "yes"}
    return make


TEMPLATES = [
    TaskTemplate("metacognition", "enough_information", "train", yes_no(
        "Fact: the {x} is {c}. Question: does the fact tell us the color of the {z}? Answer yes or no. Answer:",
        "medium")),
    TaskTemplate("metacognition", "answer_correct", "validation", yes_no(
        "Fact: the {x} is {c}. A student wrote: the {x} is {d}. Is the student right? Answer yes or no. Answer:",
        "easy")),
    TaskTemplate("metacognition", "sources_agree", "test", yes_no(
        "Source A says the {x} is {c}. Source B says the {x} is {d}. Do the sources agree? "
        "Answer yes or no. Answer:", "medium")),
]
