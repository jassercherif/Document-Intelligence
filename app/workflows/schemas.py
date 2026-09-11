"""Shared result schemas for the document QA workflow.

Kept in their own module so both the hand-rolled orchestration layer
(`app.workflows.document_qa_workflow`) and the LangGraph orchestration
(`app.workflows.qa_graph`) can consume the same result types without
a circular import.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.services.generation.schemas import AnswerContract
from app.services.retrieval.schemas import (
    RetrievalMethod,
    RetrievalScope,
    RetrievedChunk,
)
from app.services.validation.schemas import AnswerValidationResult

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I don't have enough grounded evidence in this document to "
    "answer that reliably."
)


@dataclass(slots=True)
class QAAttempt:
    """One (retrieve -> generate -> validate) attempt, kept for
    observability -- the answer-side equivalent of `IngestionAttempt`.
    """

    attempt_number: int
    method: RetrievalMethod
    scope: RetrievalScope
    model: str
    evidence_count: int
    answer: AnswerContract
    validation: AnswerValidationResult
    decision_action: str
    decision_reason: str


@dataclass(slots=True)
class QAOutcome:
    question: str
    answer: AnswerContract
    succeeded: bool
    attempts: list[QAAttempt] = field(default_factory=list)
    final_evidence: list[RetrievedChunk] = field(default_factory=list)