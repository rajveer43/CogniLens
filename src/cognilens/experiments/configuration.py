"""Validated experiment settings, loadable from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cognilens.lenses.registry import DECODER_LENSES

Intervention = Literal["ablation", "activation_patching", "restoration"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExperimentSection(_Strict):
    name: str = "experiment"
    seed: int = 42


class ModelSection(_Strict):
    name: str
    backend: str = "transformers"
    precision: str = "auto"
    revision: str | None = None
    device_map: Any = None
    load_in_4bit: bool = False


class DatasetSection(_Strict):
    name: str = Field("cognibench", description="'cognibench' or a path to an exported JSONL file")
    split: Literal["train", "validation", "test"] | None = "test"
    categories: list[str] | None = None
    per_template: int = Field(20, ge=1)


class AnalysisSection(_Strict):
    layers: Literal["all"] | list[int] = "all"
    intervention_layers: list[int] | None = Field(None, description="Default: the covered layer nearest mid-depth.")
    positions: Literal["all", "last"] = "all"
    top_k: int = Field(10, ge=1)
    only_correct: bool = Field(True, description="Intervene only where the unedited model answers correctly.")
    bootstrap_samples: int = Field(2000, ge=100)
    confidence_level: float = Field(0.95, gt=0, lt=1)


class ExperimentConfig(_Strict):
    experiment: ExperimentSection = ExperimentSection()
    model: ModelSection
    dataset: DatasetSection = DatasetSection()
    lenses: list[str] = ["logit"]
    lens_checkpoints: dict[str, str] = {}
    interventions: list[Intervention] = ["ablation"]
    analysis: AnalysisSection = AnalysisSection()

    @field_validator("lenses")
    @classmethod
    def _known(cls, names: list[str]) -> list[str]:
        unknown = [n for n in names if n not in DECODER_LENSES]
        if unknown or not names or len(set(names)) != len(names):
            raise ValueError(f"lenses must be distinct names from {sorted(DECODER_LENSES)}; got {names}")
        return names

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        data = yaml.safe_load(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError(f"{path} is not a CogniLens experiment configuration.")
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))
