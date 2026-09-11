"""QA service -- DB-aware orchestration around `DocumentQAWorkflow`.

Bridges persistence (documents, sections, conversations) and the
pure/DB-free workflow:

    SectionRepository ─► IndexedChunk list
        |
        v
    DocumentQAWorkflow.run ─► QAOutcome
        |
        v
    RagConversation persistence (append turn)
"""
from __future__ import annotations

import logging
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import get_settings
from app.models.document import DocumentStatus
from app.models.rag_conversation import RagConversation
from app.models.user import User
from app.providers.embeddings.client import (
    create_embeddings_client,
)
from app.providers.llm.client import LLMClient
from app.providers.llm.router import LLMTask, llm_router
from app.repositories.document_repository import DocumentRepository
from app.repositories.rag_conversation_repository import (
    RagConversationRepository,
)
from app.repositories.section_repository import SectionRepository
from app.services.generation.generation_service import (
    GenerationService,
)
from app.services.generation.prompt_rules import ConversationTurn
from app.services.retrieval.hierarchical_retriever import (
    HierarchicalRetriever,
)
from app.services.retrieval.hybrid_retriever import HybridRetriever
from app.services.retrieval.mappers import to_indexed_chunk
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.section_router import SectionRouter
from app.services.validation.answer_validator import AnswerValidator
from app.services.validation.retry_planner import AnswerRetryPlanner
from app.workflows.document_qa_workflow import (
    DocumentQAWorkflow,
    QAOutcome,
)

logger = logging.getLogger("documentai.documents.qa")


class DocumentNotFoundError(Exception):
    """Raised when the document does not exist or belongs to another user."""


class DocumentNotReadyError(Exception):
    """Raised when a document exists but has no retrievable sections yet."""


class DocumentQAService:

    def __init__(
        self,
        db: AsyncSession,
        embeddings_client: EmbeddingsClient | None = None,
        llm_client: LLMClient | None = None,
        workflow: DocumentQAWorkflow | None = None,
    ) -> None:
        self.db = db
        self.document_repository = DocumentRepository(db)
        self.section_repository = SectionRepository(db)
        self.conversation_repository = RagConversationRepository(db)

        settings = get_settings()

        embeddings_client = embeddings_client or create_embeddings_client()
        llm_client = llm_client or LLMClient()

        self.workflow = workflow or DocumentQAWorkflow(
            retrieval_service=RetrievalService(
                embeddings_client=embeddings_client,
                section_router=SectionRouter(
                    llm_client=llm_client,
                    model=llm_router.get_model(
                        LLMTask.QUERY_ANALYSIS
                    ),
                ),
                hierarchical_retriever=HierarchicalRetriever(),
                hybrid_retriever=HybridRetriever(),
            ),
            generation_service=GenerationService(
                llm_client=llm_client
            ),
            answer_validator=AnswerValidator(),
            retry_planner=AnswerRetryPlanner(),
        )

        self._top_k = settings.RETRIEVAL_TOP_K

    async def ask(
        self,
        *,
        document_id: UUID,
        question: str,
        user: User,
        conversation_id: UUID | None,
    ) -> tuple[QAOutcome, RagConversation]:
        document = await self.document_repository.get_by_id_for_user(
            document_id=document_id,
            user_id=user.id,
        )

        if document is None:
            raise DocumentNotReadyError("Document not found.")

        if document.status != DocumentStatus.READY:
            raise DocumentNotReadyError(
                "Document is not ready for questions "
                f"(status={document.status.value}); run "
                "POST /documents/{id}/process first."
            )

        sections = await self.section_repository.list_for_document(
            document_id
        )

        if not sections:
            raise DocumentNotReadyError(
                "Document has no processed sections; run "
                "POST /documents/{id}/process first."
            )

        chunks = [to_indexed_chunk(section) for section in sections]
        has_hierarchy = any(chunk.section_path for chunk in chunks)

        # Load the thread BEFORE running the workflow so prior turns
        # can condition the generation prompt (multi-turn QA).
        conversation = None
        if conversation_id is not None:
            conversation = (
                await self.conversation_repository
                .get_by_id_for_user(
                    conversation_id=conversation_id,
                    user_id=user.id,
                )
            )

        history = self._extract_history(
            messages=(conversation.messages if conversation else None)
            or [],
            document_id=document_id,
        )

        outcome = await self.workflow.run(
            chunks=chunks,
            has_hierarchy=has_hierarchy,
            question=question,
            top_k=self._top_k,
            history=history,
        )

        conversation = await self._persist_turn(
            conversation=conversation,
            document_id=document_id,
            user=user,
            outcome=outcome,
        )

        return outcome, conversation

    async def ask_stream(
        self,
        *,
        document_id: UUID,
        question: str,
        user: User,
        conversation_id: UUID | None,
    ):
        """Like `ask` but yields per-stage progress events, ending with
        a ``final`` event carrying the persisted conversation and the
        buildable `AskResponse`.

        The workflow's progress events are streamed through unchanged;
        the terminal event is consumed here so the turn is persisted
        before the response is finalized.
        """

        document = await self.document_repository.get_by_id_for_user(
            document_id=document_id,
            user_id=user.id,
        )

        if document is None:
            raise DocumentNotReadyError("Document not found.")

        if document.status != DocumentStatus.READY:
            raise DocumentNotReadyError(
                "Document is not ready for questions "
                f"(status={document.status.value}); run "
                "POST /documents/{id}/process first."
            )

        sections = await self.section_repository.list_for_document(
            document_id
        )

        if not sections:
            raise DocumentNotReadyError(
                "Document has no processed sections; run "
                "POST /documents/{id}/process first."
            )

        chunks = [to_indexed_chunk(section) for section in sections]
        has_hierarchy = any(chunk.section_path for chunk in chunks)

        conversation = None
        if conversation_id is not None:
            conversation = (
                await self.conversation_repository
                .get_by_id_for_user(
                    conversation_id=conversation_id,
                    user_id=user.id,
                )
            )

        history = self._extract_history(
            messages=(conversation.messages if conversation else None)
            or [],
            document_id=document_id,
        )

        async for event in self.workflow.stream(
            chunks=chunks,
            has_hierarchy=has_hierarchy,
            question=question,
            top_k=self._top_k,
            history=history,
        ):
            if event["event"] == "final":
                outcome = event["outcome"]
                conversation = await self._persist_turn(
                    conversation=conversation,
                    document_id=document_id,
                    user=user,
                    outcome=outcome,
                )
                yield {
                    **event,
                    "conversation_id": conversation.id,
                }
            else:
                yield event

    def _extract_history(
        self,
        *,
        messages: list[dict],
        document_id: UUID,
    ) -> list[ConversationTurn]:
        """Build generation-ready history from a stored thread.

        Only turns belonging to THIS document are used, so reusing a
        conversation across documents never leaks cross-document
        context into a prompt. Capped at CONVERSATION_HISTORY_TURNS
        most recent turns.
        """

        doc_key = str(document_id)

        turns: list[ConversationTurn] = []

        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get("document_id") != doc_key
                or message.get("role") not in ("user", "assistant")
                or not isinstance(message.get("content"), str)
            ):
                continue

            content = message["content"].strip()

            if not content:
                continue

            turns.append(
                ConversationTurn(
                    role=message["role"],
                    content=content,
                )
            )

        max_turns = get_settings().CONVERSATION_HISTORY_TURNS

        return turns[-max_turns:]

    async def _persist_turn(
        self,
        *,
        conversation: RagConversation | None,
        document_id: UUID,
        user: User,
        outcome: QAOutcome,
    ) -> RagConversation:
        if conversation is None:
            conversation = RagConversation(
                id=uuid4(),
                user_id=user.id,
                title=outcome.question[:255],
                messages=[],
            )
            await self.conversation_repository.create(conversation)

        messages = list(conversation.messages or [])
        messages.append(
            {
                "role": "user",
                "content": outcome.question,
                "document_id": str(document_id),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": outcome.answer.answer,
                "confidence": outcome.answer.confidence,
                "insufficient_evidence": (
                    outcome.answer.insufficient_evidence
                ),
                "succeeded": outcome.succeeded,
                "citations": [
                    citation.model_dump(mode="json")
                    for citation in outcome.answer.citations
                ],
                "attempt_count": len(outcome.attempts),
                "retrieval_method": (
                    outcome.attempts[-1].method.value
                    if outcome.attempts
                    else "unknown"
                ),
                "section_scope": (
                    " > ".join(
                        outcome.attempts[-1].scope.section_path_prefix
                    )
                    or "(whole document)"
                    if outcome.attempts
                    else "(whole document)"
                ),
                "document_id": str(document_id),
            }
        )
        conversation.messages = messages

        try:
            await self.db.commit()
            await self.db.refresh(conversation)
        except Exception:
            await self.db.rollback()

            logger.exception(
                "Failed to persist RAG conversation turn",
                extra={"conversation_id": str(conversation.id)},
            )

            raise

        return conversation
