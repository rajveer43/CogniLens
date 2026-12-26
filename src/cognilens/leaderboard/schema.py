"""The submission format. There is no score field: scores are recomputed from ``predictions.jsonl``."""

from __future__ import annotations

import datetime
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, field_validator, model_validator

FORMAT_VERSION = "1.0"
_PRIVATE = re.compile(r"[\w.+-]+@[\w-]+\.\w+|/Users/|/home/|[A-Za-z]:\\|\bhf_\w{16,}|\bgh[pousr]_\w{16,}|github_pat_|"
                      r"\bsk-[\w-]{16,}")

Text = Annotated[str, StringConstraints(min_length=1, max_length=300)]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9.-]{2,79}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Url = Annotated[str, StringConstraints(pattern=r"^https://[^\s\"'<>]+$", max_length=300)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ModelInfo(_Strict):
    name: Annotated[str, StringConstraints(pattern=r"^[\w.-]+/[\w.-]+$")] = Field(description="Hugging Face name")
    revision: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")] = Field(description="Full commit hash")
    precision: Literal["float16", "bfloat16", "float32"]
    quantization: Text | None
    num_layers: int = Field(ge=2)


class LayerCandidate(_Strict):
    """Validation counts for one candidate layer, so the choice of layer can be checked."""

    layer: int = Field(ge=0)
    n: int = Field(ge=1)
    hits: int = Field(ge=0)
    control_hits: int = Field(ge=0)

    @property
    def margin(self) -> float:
        return (self.hits - self.control_hits) / self.n


class LensInfo(_Strict):
    name: Literal["logit", "j", "jpp", "r", "template", "oracle"]
    layer: int = Field(ge=0)
    layer_selected_on: Literal["validation"]
    layer_candidates: list[LayerCandidate] = Field(min_length=1)
    fit_corpus: Text | None = Field(description="Null only for the Logit Lens, which is not fitted")
    fit_corpus_sha256: Sha256 | None
    fit_documents: int | None = Field(ge=1)
    labelled_prompts: int | None = Field(ge=1, description="J++ only")
    config: dict[str, JsonValue]

    @model_validator(mode="after")
    def _fitted_lenses_name_their_text(self):
        if self.name != "logit" and self.fit_corpus is None:
            raise ValueError("fit_corpus is required for a fitted lens")
        return self


class DatasetInfo(_Strict):
    name: Literal["cognibench"]
    seed: int
    split: Literal["test"]
    fingerprint: Sha256


class SoftwareInfo(_Strict):
    cognilens: Text
    torch: Text
    transformers: Text


class Entry(_Strict):
    """``entry.json``"""

    format_version: Literal["1.0"]
    protocol_version: Text
    track: Literal["models", "lenses"]
    submission_id: Identifier = Field(description="Also the folder name")
    submitted_by: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}$")] = Field(
        description="GitHub username")
    date: Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    model: ModelInfo
    lens: LensInfo | None
    dataset: DatasetInfo
    software: SoftwareInfo
    hardware: Text
    code_url: Url | None
    notes: Annotated[str, StringConstraints(max_length=500)]

    @field_validator("date")
    @classmethod
    def _real_date(cls, value: str) -> str:
        datetime.date.fromisoformat(value)
        return value

    @model_validator(mode="after")
    def _track_matches_lens(self):
        if (self.track == "lenses") != (self.lens is not None):
            raise ValueError("lens must be set in the lenses track and null in the models track")
        if found := _PRIVATE.search(self.model_dump_json()):
            raise ValueError(f"remove private information (email, home folder or access token): {found[0][:12]}...")
        return self


class ModelPrediction(_Strict):
    """One line of ``predictions.jsonl`` in the models track."""

    example: Text
    scorable: bool = Field(description="False if the first answer token cannot tell the two answers apart")
    answer_ids: list[int] = Field(max_length=3, description="Tokens accepted as the answer: as written, in lowercase "
                                                            "or capitalised")
    top_token: int | None
    answer_logprob: float | None = Field(le=0)
    confidence: float | None = Field(ge=0, le=1.0001)

    @model_validator(mode="after")
    def _measured_or_null(self):
        measured = [x is not None for x in (self.top_token, self.answer_logprob, self.confidence)]
        if any(m != self.scorable for m in measured) or (self.scorable and not self.answer_ids):
            raise ValueError("top_token, answer_logprob and confidence are set exactly when scorable is true")
        return self


class Conditions(_Strict):
    ablated: float
    random: float
    norm_matched: float
    sham: float
    unrelated: float | None


class ConditionsCorrect(_Strict):
    ablated: bool
    random: bool
    norm_matched: bool
    sham: bool
    unrelated: bool | None


class Ablation(_Strict):
    damage: Conditions = Field(description="Drop in answer log-probability, in nats")
    kl: Conditions
    correct: ConditionsCorrect


class LensPrediction(_Strict):
    """One line of ``predictions.jsonl`` in the lenses track."""

    example: Text
    representable: bool = Field(description="False if the lens has no direction for the concept")
    labels: list[str] = Field(max_length=10, description="Top 10 labels at the last token, best first")
    model_correct: bool | None = Field(description="Null if the example is not scorable")
    ablation: Ablation | None

    @model_validator(mode="after")
    def _ablated_when_eligible(self):
        if (self.ablation is not None) != bool(self.representable and self.model_correct):
            raise ValueError("ablation is set exactly when representable and model_correct are both true")
        return self
