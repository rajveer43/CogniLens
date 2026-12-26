from typing import Literal

from pydantic import Field, model_validator

from cognilens.lenses.base import LensConfig


class OracleLensConfig(LensConfig):
    """``mode="full"`` runs all four published stages with every weight of both copies trainable.

    ``mode="lightweight"`` is a CogniLens approximation: only the last ``trainable_blocks`` blocks are
    trained and there is no reinforcement learning. Default sizes are far below the paper's in both modes.
    """

    layer: int
    mode: Literal["full", "lightweight"] = "lightweight"
    trainable_blocks: int = Field(2, ge=1)
    ridge: float = Field(1e-2, gt=0)
    max_phrase_length: int = Field(32, ge=1)
    dictionary_lengths: tuple[int, ...] = (2, 4, 8, 16, 32)
    dictionary_positions: int = Field(2000, ge=1, description="Paper: about one million.")
    num_phrases: int = Field(10, ge=1, description="K, the phrases produced per activation.")
    teacher_phrases: int = Field(16, ge=1)
    reconstructor_steps: int = Field(500, ge=1)
    oracle_steps: int = Field(500, ge=1)
    rl_steps: int = Field(200, ge=0, description="Used only by mode='full'.")
    batch_size: int = Field(8, ge=1)
    learning_rate: float = Field(1e-4, gt=0)
    rl_learning_rate: float = Field(1e-5, gt=0)
    format_penalty: float = Field(0.05, ge=0)
    temperature: float = Field(1.0, gt=0)
    seed: int = 0

    @model_validator(mode="after")
    def _lengths(self):
        if not self.dictionary_lengths or min(self.dictionary_lengths) < 1:
            raise ValueError("dictionary_lengths needs positive phrase lengths")
        if max(self.dictionary_lengths) > self.max_phrase_length:
            raise ValueError("dictionary_lengths cannot exceed max_phrase_length, which bounds reconstructor training")
        if self.num_phrases > self.teacher_phrases:
            raise ValueError("num_phrases cannot exceed teacher_phrases")
        return self
