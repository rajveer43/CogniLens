"""Hold a fact across distractors, and use one fact for different readouts."""

from __future__ import annotations

from cognilens.benchmarks.base import TaskTemplate
from cognilens.benchmarks.integration import COLORS, NAMES, OBJECTS, PLACES

FILLER = ["The weather was mild that day.", "A train passed in the distance.", "Someone was making tea.",
          "The clock on the wall was slow.", "Two birds sat on the fence.", "The radio played quietly."]


def delayed(wording: str):
    def make(rng):
        x = rng.choice(OBJECTS)
        c, d = rng.sample(COLORS, 2)
        count = rng.choice([1, 3, 5])
        filler = " ".join(rng.sample(FILLER, count))

        def prompt(color):
            return wording.format(x=x, c=color, filler=filler)
        return {"prompt": prompt(c), "expected_answer": c, "target_information": f"the {x} is {c}",
                "distractor_information": filler, "difficulty": {1: "easy", 3: "medium", 5: "hard"}[count],
                "counterpart_prompt": prompt(d), "counterpart_answer": d}
    return make


def many_readouts(wording: str, answer: str):
    """The same kind of scene, asked about in a different way per template."""
    def make(rng):
        a, b = rng.sample(NAMES, 2)
        (p, q), (x, y) = rng.sample(PLACES, 2), rng.sample(OBJECTS, 2)

        def prompt(place, thing):
            return wording.format(a=a, b=b, p=place, x=thing)
        first, second = ((p, x), (q, x)) if answer == "place" else ((p, x), (p, y))
        return {"prompt": prompt(*first), "expected_answer": p if answer == "place" else x,
                "target_information": f"{a} is in the {p} with the {x}", "distractor_information": b,
                "difficulty": "medium", "counterpart_prompt": prompt(*second),
                "counterpart_answer": q if answer == "place" else y}
    return make


TEMPLATES = [
    TaskTemplate("working_memory", "color_statement", "train", delayed(
        "The {x} is {c}. {filler} The color of the {x} is")),
    TaskTemplate("working_memory", "color_note", "validation", delayed(
        "Remember this: the {x} was painted {c}. {filler} The {x} was painted")),
    TaskTemplate("working_memory", "color_story", "test", delayed(
        "{x} color: {c}. {filler} Asked about the {x}, she correctly said that its color was")),
    TaskTemplate("global_availability", "report_place", "train", many_readouts(
        "{a} went into the {p} with a {x}. {b} stayed outside. {a} is now in the", "place")),
    TaskTemplate("global_availability", "report_object", "validation", many_readouts(
        "{a} went into the {p} with a {x}. {b} stayed outside. The item {a} carried was the", "object")),
    TaskTemplate("global_availability", "plan_search", "test", many_readouts(
        "{a} went into the {p} with a {x}. {b} stayed outside. To find {a}, {b} should look in the", "place")),
]
