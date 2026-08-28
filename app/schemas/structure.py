"""API response schemas for the document structure endpoint.

A lean, text-free projection of a document's stored chunks: enough
to render the hierarchy (breadcrumbs, headings, page ranges) in the
UI without shipping chunk bodies or embedding vectors.
"""

from uuid import UUID

from pydantic import BaseModel


class SectionStructureItem(BaseModel):

    chunk_index: int
    kind: str
    heading_title: str | None
    heading_level: int | None

    # "Chapter > Section > Subsection"; "(root)" for flat documents.
    breadcrumb: str
    depth: int

    page_start: int
    page_end: int


class DocumentStructureResponse(BaseModel):

    document_id: UUID
    section_count: int
    items: list[SectionStructureItem]
