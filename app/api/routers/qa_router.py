import json
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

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


@router.post(
    "/{document_id}/ask/stream",
    status_code=status.HTTP_200_OK,
    response_class=StreamingResponse,
)
async def ask_document_stream(
    document_id: UUID,
    request: AskRequest,
    current_user: CurrentUser,
    service: DocumentQAService = Depends(
        get_document_qa_service,
    ),
) -> StreamingResponse:
    """
    Ask a question and stream progress as Server-Sent Events.

    Emits one ``data:`` line per stage as the retrieve -> generate ->
    validate loop runs exactly like ``POST /{id}/ask``, so the UI can
    show live progress (which section was searched, which model is
    composing, why a retry was planned) instead of a spinner.

    Event envelope (JSON in each ``data:`` line):

    - ``{"event": "retrieve", ...}`` evidence search stage
    - ``{"event": "generate", ...}`` answer composition stage
    - ``{"event": "validate", ...}`` grounding validation stage
    - ``{"event": "decision", ...}`` planned corrective move (or accept)
    - ``{"event": "final", "response": <AskResponse>, ...}`` terminal
    - ``{"event": "error", "detail": ..., "status_code": ...}``
    """

    async def event_generator():
        try:
            async for event in service.ask_stream(
                document_id=document_id,
                question=request.question,
                user=current_user,
                conversation_id=request.conversation_id,
            ):
                if event["event"] == "final":
                    outcome = event["outcome"]
                    response = AskResponse.build(
                        conversation_id=event["conversation_id"],
                        outcome=outcome,
                    )
                    payload = {
                        "event": "final",
                        "succeeded": outcome.succeeded,
                        "answer": outcome.answer.answer,
                        "confidence": outcome.answer.confidence,
                        "attempt_count": len(outcome.attempts),
                        "conversation_id": str(
                            event["conversation_id"]
                        ),
                        "response": response.model_dump(mode="json"),
                    }
                else:
                    payload = event

                yield f"data: {json.dumps(payload)}\n\n"

        except DocumentNotReadyError as exc:
            yield (
                "data: "
                + json.dumps(
                    {
                        "event": "error",
                        "detail": str(exc),
                        "status_code": status.HTTP_409_CONFLICT,
                    }
                )
                + "\n\n"
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
