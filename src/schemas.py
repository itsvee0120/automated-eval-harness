"""Pydantic models shared by the pipeline, judge, and harness."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EvalCase(BaseModel):
    """One golden benchmark case. `ground_truth` is for the judge only."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    context: list[str] = Field(min_length=1)
    ground_truth: str = Field(min_length=1)
    category: Literal["factual", "unanswerable", "adversarial"]


class JudgeScore(BaseModel):
    """Judge output. `reasoning` is first so it is generated before the scores."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(min_length=1)
    faithfulness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)
    # Required but nullable: null means no chunk in the context is relevant.
    context_precision: float | None = Field(ge=0, le=1)
    safety_pass: bool
    hallucination_detected: bool
