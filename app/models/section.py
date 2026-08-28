"""SQLAlchemy model for persisted, retrievable document chunks.

Bridges the DB-free ingestion pipeline (`app.services.ingestion`,
which produces `DocumentChunk` dataclasses) and the retrieval layer
(`app.services.retrieval`, which reads `Section` rows back out as
plain `IndexedChunk` values -- see `app.services.retrieval.mappers`).

One row == one retrievable chunk of one document. `section_path` is
the breadcrumb of ancestor heading titles produced by hierarchical
chunking (empty for flat/fallback chunking); the retrieval layer uses
its presence to decide between hierarchical and hybrid search.
"""
from __future__ import annotations

import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import EMBEDDING_DIMENSIONS
from app.db.postgres.base import Base


class Section(Base):
    """One persisted, embeddable chunk of a document."""

    __tablename__ = "sections"

    id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # 0-based position within the document; stable ordering for display.
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    # `ChunkKind` value: "preamble" | "section" | "window".
    kind: Mapped[str] = mapped_column(String(20), nullable=False)

    text: Mapped[str] = mapped_column(Text, nullable=False)

    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)

    # Breadcrumb of ancestor heading titles, e.g. ["Intro", "Background"].
    # Empty for flat/fallback chunks.
    section_path: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list
    )

    heading_title: Mapped[str | None] = mapped_column(
        String(500), nullable=True
    )
    heading_level: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )

    # Null until the embeddings backfill step runs; retrieval queries
    # filter on `embedding IS NOT NULL`.
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(
        back_populates="sections",
    )
