"""API response schemas for the question-answering endpoint.

Exposes the same kind of observability the ingestion report gives
for outline acquisition, but for the answer-validation retry loop:
every attempt, what was retrieved, why it was or wasn't accepted,
and what changed before the next attempt.
"""
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from app.workflows.document_qa_workflow import QAOutcome


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: UUID | None = Field(
        default=None,
        description=(
            "Existing conversation to append this turn to. Omit to "
            "start a new conversation."
        ),
    )


class CitationResponse(BaseModel):
    source_id: int
    quote: str
    breadcrumb: str
    page_start: int
    page_end: int


class QAAttemptResponse(BaseModel):
    attempt_number: int
    method: str
    section_scope: str
    top_k: int
    model: str
    evidence_count: int
    validation_score: float
    validation_is_valid: bool
    decision_action: str
    decision_reason: str


class AskResponse(BaseModel):
    conversation_id: UUID
    question: str
    answer: str
    confidence: str
    insufficient_evidence: bool
    succeeded: bool
    citations: list[CitationResponse]
    attempts: list[QAAttemptResponse]

    @classmethod
    def build(
        cls,
        conversation_id: UUID,
        outcome: QAOutcome,
    ) -> "AskResponse":
        evidence = outcome.final_evidence

        citations = [
            CitationResponse(
                source_id=citation.source_id,
                quote=citation.quote,
                breadcrumb=evidence[
                    citation.source_id - 1
                ].chunk.breadcrumb,
                page_start=evidence[
                    citation.source_id - 1
                ].chunk.page_start,
                page_end=evidence[
                    citation.source_id - 1
                ].chunk.page_end,
            )
            for citation in outcome.answer.citations
            if 1 <= citation.source_id <= len(evidence)
        ]

        attempts = [
            QAAttemptResponse(
                attempt_number=attempt.attempt_number,
                method=attempt.method.value,
                section_scope=(
                    " > ".join(
                        attempt.scope.section_path_prefix
                    )
                    or "(whole document)"
                ),
                top_k=attempt.scope.top_k,
                model=attempt.model,
                evidence_count=attempt.evidence_count,
                validation_score=attempt.validation.score,
                validation_is_valid=attempt.validation.is_valid,
                decision_action=attempt.decision_action,
                decision_reason=attempt.decision_reason,
            )
            for attempt in outcome.attempts
        ]

        return cls(
            conversation_id=conversation_id,
            question=outcome.question,
            answer=outcome.answer.answer,
            confidence=outcome.answer.confidence,
            insufficient_evidence=(
                outcome.answer.insufficient_evidence
            ),
            succeeded=outcome.succeeded,
            citations=citations,
            attempts=attempts,
        )
