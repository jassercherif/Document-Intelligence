from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres.session import get_db
from app.repositories.rag_conversation_repository import (
    RagConversationRepository,
)


def get_conversation_repository(
    db: AsyncSession = Depends(get_db),
) -> RagConversationRepository:
    return RagConversationRepository(db)
