"""Maps persisted `Section` rows to DB-free `IndexedChunk` values."""
from __future__ import annotations

from app.models.section import Section
from app.services.retrieval.schemas import IndexedChunk


def to_indexed_chunk(section: Section) -> IndexedChunk:
    return IndexedChunk(
        id=str(section.id),
        text=section.text,
        section_path=tuple(section.section_path or ()),
        heading_title=section.heading_title,
        page_start=section.page_start,
        page_end=section.page_end,
        embedding=(
            tuple(float(v) for v in section.embedding)
            if section.embedding is not None
            else None
        ),
    )
