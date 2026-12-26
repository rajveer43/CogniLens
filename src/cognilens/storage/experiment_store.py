"""An experiment directory: a manifest plus append-only JSONL stages, so an interrupted run can resume."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


class ExperimentStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / name

    def write_json(self, name: str, value: Any) -> None:
        """Written to a temporary file first, so a crash never leaves half a file."""
        temporary = self.path(name + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
        os.replace(temporary, self.path(name))

    def read_json(self, name: str) -> Any:
        return json.loads(self.path(name).read_text()) if self.path(name).exists() else None

    def rows(self, stage: str) -> list[dict]:
        """Finished rows. A line cut off by a crash can only be the last one; it is removed."""
        path = self.path(f"{stage}.jsonl")
        if not path.exists():
            return []
        text = path.read_text()
        complete, _, partial = text.rpartition("\n")
        if partial:
            path.write_text(complete + "\n" if complete else "")
        return [json.loads(line) for line in complete.splitlines() if line]

    def run_stage(self, stage: str, items: Iterable[Any], key: Callable[[Any], str],
                  work: Callable[[Any], list[dict]]) -> list[dict]:
        """Do ``work`` for items not yet recorded. Each item is one line, so it is saved whole or not at all."""
        rows = self.rows(stage)
        done = {row["key"] for row in rows}
        with open(self.path(f"{stage}.jsonl"), "a") as f:
            for item in items:
                if key(item) in done:
                    continue
                row = {"key": key(item), "records": work(item)}
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                rows.append(row)
        return [record for row in rows for record in row["records"]]
