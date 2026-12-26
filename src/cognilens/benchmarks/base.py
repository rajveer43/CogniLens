"""Benchmark examples, template-level splits and export."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

Split = Literal["train", "validation", "test"]


class BenchmarkExample(BaseModel):
    """``counterpart_prompt`` is the same template with other content, as a source for activation patching."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    task: str
    prompt: str
    target_information: str
    distractor_information: str
    expected_answer: str
    difficulty: Literal["easy", "medium", "hard"]
    control_type: str
    template_id: str
    split: Split
    intermediate: str | None = None  # an unstated concept a lens might reveal
    control_concept: str | None = None  # an equally plausible concept that is not the target
    counterpart_prompt: str | None = None
    counterpart_answer: str | None = None
    human_validated: bool = False


@dataclass(frozen=True)
class TaskTemplate:
    """``make(rng)`` returns the example's content fields; wordings of one task are separate templates."""

    task: str
    name: str
    split: Split
    make: Callable[[random.Random], dict]


class Benchmark:
    version = "0"

    def __init__(self, examples: Iterable[BenchmarkExample], seed: int | None = None):
        self.examples = list(examples)
        self.seed = seed
        if len({e.id for e in self.examples}) != len(self.examples):
            raise ValueError("Example ids must be unique.")

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self):
        return iter(self.examples)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256("\n".join(e.model_dump_json() for e in self.examples).encode()).hexdigest()

    def filter(self, *, split: str | None = None, task: str | None = None, validated: bool | None = None):
        kept = [e for e in self.examples if (split is None or e.split == split) and (task is None or e.task == task)
                and (validated is None or e.human_validated == validated)]
        return type(self)(kept, self.seed)

    def to_jsonl(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("".join(e.model_dump_json() + "\n" for e in self.examples))

    def to_csv(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, list(BenchmarkExample.model_fields))
            writer.writeheader()
            writer.writerows(e.model_dump() for e in self.examples)

    @classmethod
    def from_jsonl(cls, path: str | Path):
        """Load exported or hand-written examples; set ``human_validated`` on those a person has checked."""
        lines = Path(path).read_text().splitlines()
        return cls([BenchmarkExample(**json.loads(line)) for line in lines if line.strip()])
