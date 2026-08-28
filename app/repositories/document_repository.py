from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.document import Document
from app.repositories.base import BaseRepository


class DocumentRepository(BaseRepository):

    def __init__(self, db: AsyncSession):
        super().__init__(db)

    async def create(self, document: Document) -> Document:
        self.db.add(document)
        await self.db.flush()
        return document


    async def claim_for_processing(
        self,
        document_id: UUID,
        user_id: UUID,
    ) -> Document | None:
        """Atomically claim a document for processing.

        The UPDATE predicate closes the check-then-set race where two
        requests could both observe a non-processing document and ingest
        it concurrently. The caller commits the claim before CPU/network
        work starts.
        """
        from app.models.document import DocumentStatus

        result = await self.db.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.user_id == user_id,
                Document.status != DocumentStatus.PROCESSING,
            )
            .values(status=DocumentStatus.PROCESSING)
            .returning(Document.id)
        )
        claimed_id = result.scalar_one_or_none()
        if claimed_id is None:
            return None

        await self.db.commit()
        return await self.get_by_id_for_user(
            document_id=document_id,
            user_id=user_id,
        )

    async def get_by_id_for_user(
        self, document_id: UUID, user_id: UUID
    ) -> Document | None:
        result = await self.db.execute(
            select(Document)
            .options(selectinload(Document.file))
            .where(
                Document.id == document_id,
                Document.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def get_by_checksum(self, checksum: str) -> Document | None:
        result = await self.db.execute(
            select(Document).where(Document.checksum == checksum)
        )
        return result.scalar_one_or_none()

    async def count_for_user(self, user_id: UUID) -> int:
        result = await self.db.execute(
            select(func.count()).where(Document.user_id == user_id)
        )
        return result.scalar_one()

    async def list_for_user(
        self,
        user_id: UUID,
        skip: int = 0,
        limit: int = 50,
    ) -> list[Document]:
        result = await self.db.execute(
            select(Document)
            .where(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def delete(self, document: Document) -> None:
        await self.db.delete(document)
        await self.db.flush()
