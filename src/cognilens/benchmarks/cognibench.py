"""CogniBench: small synthetic tasks inspired by Global Workspace Theory.

It is unrelated to the WorkspaceBench of Blank, Bhatia, Ong and Nanda (2026), which evaluates
activation-to-text tools. Scores describe task behaviour and are not a measure of consciousness.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from cognilens.benchmarks import attention, controls, integration, metacognition, working_memory
from cognilens.benchmarks.base import Benchmark, BenchmarkExample, TaskTemplate

_TEMPLATES: list[TaskTemplate] = [
    *integration.TEMPLATES, *working_memory.TEMPLATES, *attention.TEMPLATES, *metacognition.TEMPLATES,
    *controls.TEMPLATES]
CONTROL_TASK = "automatic_control"


def register_template(template: TaskTemplate) -> None:
    """Add a template to every benchmark created afterwards."""
    if any((t.task, t.name) == (template.task, template.name) for t in _TEMPLATES):
        raise ValueError(f"Template {template.task}/{template.name} already exists.")
    _TEMPLATES.append(template)


def task_names() -> list[str]:
    return sorted({t.task for t in _TEMPLATES})


class CogniBench(Benchmark):
    version = "1"

    @classmethod
    def create(cls, categories: Iterable[str] | None = None, seed: int = 42, per_template: int = 20,
               include_controls: bool = True) -> CogniBench:
        """Generate examples. Each split uses its own wordings, so a test score is on unseen templates.

        Templates with few combinations yield fewer than ``per_template`` examples rather than duplicates.
        """
        wanted = list(categories) if categories is not None else task_names()
        unknown = sorted(set(wanted) - set(task_names()))
        if unknown or not wanted:
            raise ValueError(f"Unknown categories {unknown}; available: {task_names()}")
        if include_controls and CONTROL_TASK not in wanted:
            wanted.append(CONTROL_TASK)
        examples = []
        for template in (t for t in _TEMPLATES if t.task in wanted):
            rng = random.Random(f"{seed}/{template.task}/{template.name}")
            seen: set[str] = set()
            answers = {"yes": 0, "no": 0}
            for _ in range(per_template * 20):
                if len(seen) == per_template:
                    break
                fields = template.make(rng)
                if fields["prompt"] in seen:
                    continue
                answer = fields["expected_answer"]
                if answer in answers:  # keep yes/no items half and half in every split
                    if answers[answer] >= (per_template + 1) // 2:
                        continue
                    answers[answer] += 1
                seen.add(fields["prompt"])
                fields.setdefault("control_concept", fields["counterpart_answer"])
                examples.append(BenchmarkExample(
                    id=f"cognibench_{len(examples):04d}", task=template.task, split=template.split,
                    template_id=f"{template.task}/{template.name}",
                    control_type="automatic" if template.task == CONTROL_TASK else "matched_control", **fields))
        return cls(examples, seed)
