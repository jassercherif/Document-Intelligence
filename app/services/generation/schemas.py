"""Typed answer contract.

The model must return this shape, not free text: citations are
structured and checkable (see `app.services.validation.answer_validator`),
and `insufficient_evidence` gives the model an explicit, first-class
way to say "I don't know" instead of guessing.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_id: int = Field(
        ...,
        description=(
            "1-based index into the numbered evidence sources "
            "given in the prompt."
        ),
    )
    quote: str = Field(
        ...,
        description=(
            "Short verbatim excerpt copied from that source "
            "supporting the claim."
        ),
    )


class AnswerContract(BaseModel):
    answer: str = Field(
        default="",
        description="The answer to the question, or empty if unknown.",
    )
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    insufficient_evidence: bool = Field(
        default=False,
        description=(
            "True when the provided sources do not contain enough "
            "information to answer reliably."
        ),
    )
