"""API response schemas for conversation endpoints.

A conversation is a durable QA thread. Stored messages are plain
JSONB dicts, so these schemas also act as the read-side validation
layer: malformed historical rows degrade gracefully instead of
breaking the whole thread listing.
"""
from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class ConversationMessageResponse(BaseModel):
    role: str
    content: str
    document_id: str | None = None
    confidence: str | None = None
    insufficient_evidence: bool = False
    succeeded: bool = True
    citations: list[dict] = Field(default_factory=list)
    attempt_count: int = 0


class ConversationSummaryResponse(BaseModel):
    """Thread header for lists -- no message payloads."""

    id: UUID
    title: str | None
    created_at: datetime
    updated_at: datetime
    document_id: str | None = None
    turn_count: int

    @classmethod
    def from_conversation(
        cls,
        conversation,
    ) -> "ConversationSummaryResponse":
        messages = [
            m
            for m in (conversation.messages or [])
            if isinstance(m, dict)
        ]

        # A "turn" is a user/assistant pair.
        turn_count = sum(
            1 for m in messages if m.get("role") == "user"
        )

        document_ids = {
            str(m.get("document_id"))
            for m in messages
            if m.get("document_id")
        }

        return cls(
            id=conversation.id,
            title=conversation.title,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            document_id=(
                next(iter(document_ids))
                if len(document_ids) == 1
                else None
            ),
            turn_count=turn_count,
        )


class ConversationDetailResponse(ConversationSummaryResponse):
    messages: list[ConversationMessageResponse]

    @classmethod
    def from_conversation(
        cls,
        conversation,
    ) -> "ConversationDetailResponse":
        summary = ConversationSummaryResponse.from_conversation(
            conversation
        )

        return cls(
            **summary.model_dump(),
            messages=[
                _coerce_message(m)
                for m in (conversation.messages or [])
                if isinstance(m, dict)
            ],
        )


def _coerce_message(
    message: dict,
) -> ConversationMessageResponse:
    """Map one stored JSONB row to the response schema defensively.

    Historical rows may predate a schema change (missing fields,
    wrong types); degrade per-field instead of dropping the thread.
    """

    try:
        attempt_count = int(message.get("attempt_count") or 0)
    except (TypeError, ValueError):
        attempt_count = 0

    citations = [
        citation
        for citation in (message.get("citations") or [])
        if isinstance(citation, dict)
    ]

    content = message.get("content")

    if not isinstance(content, str):
        content = ""

    role = message.get("role")

    if role not in ("user", "assistant"):
        role = "user"

    confidence = message.get("confidence")

    return ConversationMessageResponse(
        role=role,
        content=content,
        document_id=message.get("document_id"),
        confidence=(
            confidence
            if confidence in ("high", "medium", "low")
            else None
        ),
        insufficient_evidence=bool(
            message.get("insufficient_evidence", False)
        ),
        succeeded=bool(message.get("succeeded", True)),
        citations=citations,
        attempt_count=attempt_count,
    )
