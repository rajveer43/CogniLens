"""Tasks whose answer needs two separate pieces of the prompt, and the same facts used in new ways."""

from __future__ import annotations

from cognilens.benchmarks.base import TaskTemplate

NAMES = ["Anna", "Ben", "Clara", "David", "Emma", "Frank", "Grace", "Henry"]
PLACES = ["kitchen", "garden", "office", "garage", "library", "bedroom"]
OBJECTS = ["key", "book", "phone", "hat", "cup", "ball"]
COLORS = ["red", "blue", "green", "black", "white", "yellow"]


def two_facts(wording: str):
    """Person -> object -> place; the object links the facts and is never named in the question."""
    def make(rng):
        (a, b), (x, y), (p, q) = (rng.sample(pool, 2) for pool in (NAMES, OBJECTS, PLACES))

        def prompt(first, second):
            return wording.format(a=a, b=b, x=x, y=y, p=first, q=second)
        return {"prompt": prompt(p, q), "expected_answer": p, "difficulty": "medium",
                "target_information": f"{a} has the {x}; it is in the {p}",
                "distractor_information": f"{b} has the {y}; it is in the {q}",
                "intermediate": x, "control_concept": y,
                "counterpart_prompt": prompt(q, p), "counterpart_answer": q}
    return make


def comparison(wording: str):
    def make(rng):
        a, b, c = rng.sample(NAMES, 3)

        def prompt(tall, short):
            return wording.format(a=tall, b=b, c=short)
        return {"prompt": prompt(a, c), "expected_answer": a, "target_information": f"{a} > {b} > {c}",
                "distractor_information": b, "difficulty": "hard",
                "counterpart_prompt": prompt(c, a), "counterpart_answer": c}
    return make


TEMPLATES = [
    TaskTemplate("information_integration", "owner_place", "train", two_facts(
        "{a} owns the {x}. {b} owns the {y}. The {x} is in the {p}. The {y} is in the {q}. "
        "The thing that {a} owns is in the")),
    TaskTemplate("information_integration", "carry_place", "validation", two_facts(
        "The {y} was left in the {q}, and the {x} was left in the {p}. {b} is looking for the {y}. "
        "{a} is looking for the {x}. {a} should go to the")),
    TaskTemplate("information_integration", "gift_place", "test", two_facts(
        "{a} received the {x} as a gift, while {b} received the {y}. The {y} is kept in the {q}. "
        "The {x} is kept in the {p}. {a}'s gift is kept in the")),
    TaskTemplate("flexible_generalization", "taller", "train", comparison(
        "{a} is taller than {b}. {b} is taller than {c}. The tallest of the three is")),
    TaskTemplate("flexible_generalization", "older", "validation", comparison(
        "{b} is older than {c}. {a} is older than {b}. The oldest of the three is")),
    TaskTemplate("flexible_generalization", "invented_relation", "test", comparison(
        "In this game, a higher player beats a lower one. {b} beats {c}. {a} beats {b}. The highest player is")),
]
