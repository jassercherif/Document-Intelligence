"""Persistence for retrievable document chunks (`Section` rows).

Keeps SQL out of the retrieval/generation/validation layers: those
packages only ever see plain `IndexedChunk` values (see
`app.services.retrieval.mappers.to_indexed_chunk`), never the ORM
model or a session.
"""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.section import Section
from app.repositories.base import BaseRepository


class SectionRepository(BaseRepository):

    def __init__(self, db: AsyncSession):
        super().__init__(db)

    async def replace_for_document(
        self,
        document_id: UUID,
        sections: list[Section],
    ) -> list[Section]:
        """Atomically swap a document's chunks for a new set.

        Reprocessing a document (re-running `/documents/{id}/process`)
        must be idempotent: stale chunks from a previous ingestion run
        must not linger and be retrieved alongside -- or instead of --
        the current ones.
        """

        await self.db.execute(
            delete(Section).where(
                Section.document_id == document_id
            )
        )

        for section in sections:
            self.db.add(section)

        await self.db.flush()

        return sections

    async def list_for_document(
        self,
        document_id: UUID,
    ) -> list[Section]:
        result = await self.db.execute(
            select(Section)
            .where(Section.document_id == document_id)
            .order_by(Section.chunk_index)
        )
        return list(result.scalars().all())

    async def list_structure(self, document_id: UUID) -> list:
        """Lean chunk projection for the Structure UI (no text/embedding).

        Returns plain rows (named tuples) with just the hierarchy
        metadata; keeps the payload small even for large documents.
        """

        result = await self.db.execute(
            select(
                Section.chunk_index,
                Section.kind,
                Section.heading_title,
                Section.heading_level,
                Section.section_path,
                Section.page_start,
                Section.page_end,
            )
            .where(Section.document_id == document_id)
            .order_by(Section.chunk_index)
        )
        return list(result.all())

    async def count_for_document(
        self,
        document_id: UUID,
    ) -> int:
        result = await self.db.execute(
            select(func.count())
            .select_from(Section)
            .where(Section.document_id == document_id)
        )
        return result.scalar_one()
