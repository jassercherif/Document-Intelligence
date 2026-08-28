"""Question-answering workflow: retrieve -> generate -> validate,
retrying with a concretely different retrieval scope, retrieval
strategy, or model until validation passes or attempts are
exhausted.

This is the closed loop the ingestion pipeline's outline-recovery
loop (`app.services.ingestion.pipeline.IngestionPipeline`) already
has and this project's answer-generation side was missing: validation
here is not a terminal filter -- a failure always produces a
concretely different next attempt (see `AnswerRetryPlanner`), and
exhausting attempts returns an honest "insufficient evidence" answer
rather than a confident, unsupported one.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.providers.llm.router import LLMRouter, LLMTask, llm_router
from app.services.generation.generation_service import GenerationService
from app.services.generation.prompt_rules import ConversationTurn
from app.services.generation.schemas import AnswerContract
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalMethod,
    RetrievalScope,
    RetrievedChunk,
)
from app.services.validation.answer_validator import AnswerValidator
from app.services.validation.retry_planner import (
    AnswerRecoveryActionType,
    AnswerRetryPlanner,
)
from app.services.validation.schemas import AnswerValidationResult

logger = logging.getLogger("documentai.workflows.qa")

_INSUFFICIENT_EVIDENCE_MESSAGE = (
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


class DocumentQAWorkflow:

    def __init__(
        self,
        retrieval_service: RetrievalService,
        generation_service: GenerationService,
        answer_validator: AnswerValidator | None = None,
        retry_planner: AnswerRetryPlanner | None = None,
        router: LLMRouter | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.generation_service = generation_service
        self.answer_validator = answer_validator or AnswerValidator()
        self.retry_planner = retry_planner or AnswerRetryPlanner()
        self.router = router or llm_router

    async def run(
        self,
        *,
        chunks: list[IndexedChunk],
        has_hierarchy: bool,
        question: str,
        top_k: int = 6,
        history: list[ConversationTurn] | None = None,
    ) -> QAOutcome:
        available_section_paths = sorted(
            {c.section_path for c in chunks if c.section_path}
        )

        method = (
            RetrievalMethod.HIERARCHICAL
            if has_hierarchy
            else RetrievalMethod.HYBRID
        )
        scope = RetrievalScope(top_k=top_k)
        model = self.router.get_model(LLMTask.GENERATION)

        attempts: list[QAAttempt] = []
        attempt_number = 0
        evidence: list[RetrievedChunk] = []
        answer = AnswerContract(insufficient_evidence=True)

        while True:
            attempt_number += 1

            retrieval_result = await self.retrieval_service.retrieve(
                chunks=chunks,
                has_hierarchy=(
                    method == RetrievalMethod.HIERARCHICAL
                ),
                question=question,
                scope=scope,
                route=(
                    attempt_number == 1
                    and method == RetrievalMethod.HIERARCHICAL
                ),
            )
            scope = retrieval_result.scope
            method = retrieval_result.method
            evidence = retrieval_result.chunks

            answer, _prompt = await self.generation_service.generate(
                question,
                evidence,
                model=model,
                history=history,
            )
            validation = self.answer_validator.validate(
                answer, evidence
            )

            decision = self.retry_planner.plan(
                validation=validation,
                question=question,
                current_scope=scope,
                current_method=method,
                current_model=model,
                available_section_paths=available_section_paths,
                attempt_number=attempt_number,
            )

            attempts.append(
                QAAttempt(
                    attempt_number=attempt_number,
                    method=method,
                    scope=scope,
                    model=model,
                    evidence_count=len(evidence),
                    answer=answer,
                    validation=validation,
                    decision_action=decision.action.value,
                    decision_reason=decision.reason,
                )
            )

            logger.info(
                "QA attempt evaluated",
                extra={
                    "attempt_number": attempt_number,
                    "method": method.value,
                    "action": decision.action.value,
                    "validation_score": validation.score,
                    "is_valid": validation.is_valid,
                    "model": model,
                },
            )

            if decision.action == AnswerRecoveryActionType.ACCEPT:
                return QAOutcome(
                    question=question,
                    answer=answer,
                    succeeded=True,
                    attempts=attempts,
                    final_evidence=evidence,
                )

            if decision.action == AnswerRecoveryActionType.GIVE_UP:
                forced = (
                    answer
                    if answer.insufficient_evidence
                    else AnswerContract(
                        answer=_INSUFFICIENT_EVIDENCE_MESSAGE,
                        citations=[],
                        confidence="low",
                        insufficient_evidence=True,
                    )
                )
                return QAOutcome(
                    question=question,
                    answer=forced,
                    succeeded=False,
                    attempts=attempts,
                    final_evidence=evidence,
                )

            if (
                decision.action
                == AnswerRecoveryActionType.SWITCH_TO_HYBRID
            ):
                method = RetrievalMethod.HYBRID
                scope = RetrievalScope(
                    top_k=scope.top_k,
                    tried_prefixes=(
                        scope.tried_prefixes
                        | {scope.section_path_prefix}
                    ),
                )
                continue

            if decision.next_scope is not None:
                scope = decision.next_scope

            if decision.next_model is not None:
                model = decision.next_model
