"""Conversation API routes.

QA threads are durable: every turn (question, answer, citations,
attempt trace) is persisted in `rag_conversations`. These endpoints
let the UI list a document's past threads and replay any of them,
which is what makes follow-up questions and result inspection
possible across sessions.
"""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.dependencies.conversation_dependencies import (
    get_conversation_repository,
)
from app.core.dependencies import CurrentUser
from app.repositories.rag_conversation_repository import (
    RagConversationRepository,
)
from app.schemas.conversations import (
    ConversationDetailResponse,
    ConversationSummaryResponse,
)

router = APIRouter(
    prefix="/conversations",
    tags=["Conversations"],
)


@router.get(
    "",
    response_model=list[ConversationSummaryResponse],
    status_code=status.HTTP_200_OK,
    summary="List the authenticated user's conversations",
)
async def list_conversations(
    current_user: CurrentUser,
    document_id: UUID | None = Query(
        default=None,
        description="Only conversations containing turns about this document.",
    ),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    repository: RagConversationRepository = Depends(
        get_conversation_repository,
    ),
) -> list[ConversationSummaryResponse]:
    if document_id is not None:
        conversations = (
            await repository.list_for_document(
                user_id=current_user.id,
                document_id=document_id,
                skip=skip,
                limit=limit,
            )
        )
    else:
        conversations = await repository.list_for_user(
            user_id=current_user.id,
            skip=skip,
            limit=limit,
        )

    return [
        ConversationSummaryResponse.from_conversation(conversation)
        for conversation in conversations
    ]


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Replay one conversation with full messages",
)
async def get_conversation(
    conversation_id: UUID,
    current_user: CurrentUser,
    repository: RagConversationRepository = Depends(
        get_conversation_repository,
    ),
) -> ConversationDetailResponse:
    conversation = await repository.get_by_id_for_user(
        conversation_id=conversation_id,
        user_id=current_user.id,
    )

    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    return ConversationDetailResponse.from_conversation(conversation)
