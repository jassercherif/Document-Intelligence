from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.rag_conversation import RagConversation
from app.repositories.base import BaseRepository


class RagConversationRepository(BaseRepository):

    def __init__(self, db: AsyncSession):
        super().__init__(db)

    async def create(
        self, conversation: RagConversation
    ) -> RagConversation:
        self.db.add(conversation)
        await self.db.flush()
        return conversation

    async def get_by_id_for_user(
        self, conversation_id: UUID, user_id: UUID
    ) -> RagConversation | None:
        result = await self.db.execute(
            select(RagConversation).where(
                RagConversation.id == conversation_id,
                RagConversation.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def list_for_user(
        self,
        user_id: UUID,
        skip: int = 0,
        limit: int = 50,
    ) -> list[RagConversation]:
        result = await self.db.execute(
            select(RagConversation)
            .where(RagConversation.user_id == user_id)
            .order_by(RagConversation.updated_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def list_for_document(
        self,
        user_id: UUID,
        document_id: UUID,
        skip: int = 0,
        limit: int = 50,
    ) -> list[RagConversation]:
        """Threads that contain at least one turn about `document_id`.

        Uses JSONB containment (`messages @> ...`) which the GIN index
        on `rag_conversations.messages` serves efficiently.
        """

        result = await self.db.execute(
            select(RagConversation)
            .where(
                RagConversation.user_id == user_id,
                RagConversation.messages.contains(
                    [{"document_id": str(document_id)}]
                ),
            )
            .order_by(RagConversation.updated_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())
