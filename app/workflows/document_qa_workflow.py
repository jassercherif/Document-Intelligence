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

The retry loop is orchestrated by an explicit LangGraph state graph
(see `app.workflows.qa_graph`) that adds per-stage observability,
live progress streaming (`astream`), and a clear `apply` boundary
where the retry planner's corrective change (scope, method, or model)
is materialized before the next retrieval.
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from app.providers.llm.router import LLMRouter, llm_router
from app.services.generation.generation_service import GenerationService
from app.services.generation.prompt_rules import ConversationTurn
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.schemas import IndexedChunk
from app.services.validation.answer_validator import AnswerValidator
from app.services.validation.retry_planner import AnswerRetryPlanner
from app.workflows.qa_graph import (
    build_qa_graph,
    run_qa_graph,
    stream_qa_graph,
)
from app.workflows.schemas import (
    INSUFFICIENT_EVIDENCE_MESSAGE as _INSUFFICIENT_EVIDENCE_MESSAGE,
    QAAttempt,
    QAOutcome,
)

logger = logging.getLogger("documentai.workflows.qa")

__all__ = [
    "DocumentQAWorkflow",
    "QAAttempt",
    "QAOutcome",
    "_INSUFFICIENT_EVIDENCE_MESSAGE",
]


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

        self._graph = build_qa_graph(
            retrieval_service=self.retrieval_service,
            generation_service=self.generation_service,
            answer_validator=self.answer_validator,
            retry_planner=self.retry_planner,
            router=self.router,
        )

    async def run(
        self,
        *,
        chunks: list[IndexedChunk],
        has_hierarchy: bool,
        question: str,
        top_k: int = 6,
        history: list[ConversationTurn] | None = None,
    ) -> QAOutcome:
        return await run_qa_graph(
            self._graph,
            chunks=chunks,
            has_hierarchy=has_hierarchy,
            question=question,
            top_k=top_k,
            history=history,
            router=self.router,
        )

    async def stream(
        self,
        *,
        chunks: list[IndexedChunk],
        has_hierarchy: bool,
        question: str,
        top_k: int = 6,
        history: list[ConversationTurn] | None = None,
    ) -> AsyncIterator[dict]:
        """Yield per-stage progress events, ending with a ``final``
        event whose ``outcome`` key holds the live `QAOutcome`.
        """
        async for event in stream_qa_graph(
            self._graph,
            chunks=chunks,
            has_hierarchy=has_hierarchy,
            question=question,
            top_k=top_k,
            history=history,
            router=self.router,
        ):
            yield event