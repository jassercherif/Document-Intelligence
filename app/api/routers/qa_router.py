from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies.qa_dependencies import (
    get_document_qa_service,
)
from app.core.dependencies import CurrentUser
from app.schemas.qa import AskRequest, AskResponse
from app.services.documents.qa_service import (
    DocumentNotReadyError,
    DocumentQAService,
)

router = APIRouter(
    prefix="/documents",
    tags=["Question Answering"],
)


@router.post(
    "/{document_id}/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
)
async def ask_document(
    document_id: UUID,
    request: AskRequest,
    current_user: CurrentUser,
    service: DocumentQAService = Depends(
        get_document_qa_service,
    ),
) -> AskResponse:
    """
    Ask a question about a processed document.

    Runs the retrieve -> generate -> validate loop: retrieval is
    hierarchical (table-of-contents-scoped) when the document has a
    reliable outline, hybrid BM25 + vector otherwise. If the
    generated answer fails grounding validation, the loop retries
    with a concretely different retrieval scope, retrieval strategy,
    or model (see `app.services.validation.retry_planner`) instead of
    silently repeating; when attempts are exhausted it returns an
    honest "insufficient evidence" answer rather than an unsupported
    one. Every attempt is included in the response for observability.
    """

    try:
        outcome, conversation = await service.ask(
            document_id=document_id,
            question=request.question,
            user=current_user,
            conversation_id=request.conversation_id,
        )

    except DocumentNotReadyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return AskResponse.build(
        conversation_id=conversation.id,
        outcome=outcome,
    )
