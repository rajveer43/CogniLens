"""Use the cued item and ignore equally salient others."""

from __future__ import annotations

from cognilens.benchmarks.base import TaskTemplate
from cognilens.benchmarks.integration import COLORS, OBJECTS


def cued(wording: str):
    def make(rng):
        x, y, z = rng.sample(OBJECTS, 3)
        c, d, e = rng.sample(COLORS, 3)

        def prompt(first, second):
            return wording.format(x=x, y=y, z=z, c=first, d=second, e=e)
        return {"prompt": prompt(c, d), "expected_answer": c, "target_information": f"the {x} is {c}",
                "distractor_information": f"the {y} is {d}; the {z} is {e}", "difficulty": "medium",
                "counterpart_prompt": prompt(d, c), "counterpart_answer": d}
    return make


TEMPLATES = [
    TaskTemplate("selective_attention", "only_cued", "train", cued(
        "Only the {x} matters. The {y} is {d}. The {x} is {c}. The {z} is {e}. The {x} is")),
    TaskTemplate("selective_attention", "ignore_others", "validation", cued(
        "Ignore the {y} and the {z}. The {z} is {e}, the {x} is {c}, and the {y} is {d}. The one to report is")),
    TaskTemplate("selective_attention", "question_after", "test", cued(
        "There is a {d} {y}, a {c} {x} and a {e} {z}. The color of the {x} is")),
]
