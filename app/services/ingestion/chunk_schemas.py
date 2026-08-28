"""Domain schemas for document chunking.

Chunking is the bridge between ingestion and retrieval:

    ParsedDocument + DocumentOutline
          ↓
    DocumentChunker
          ↓
    list[DocumentChunk]

These models are pure data. They depend on nothing outside this
package so that chunking stays unit-testable without a database,
an embedding provider, or a PDF library.

Retrieval contract notes:

    * `section_path` is the breadcrumb of heading titles, from the
      top-level ancestor down to the section the chunk belongs to.
      It powers hierarchical (table-of-contents) navigation.

    * `kind` records which strategy produced the chunk. Documents
      ingested with `ChunkingStrategy.FLAT` must be routed to the
      unstructured (BM25 + vector) retrieval strategy instead of
      hierarchical navigation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class ChunkingStrategy(StrEnum):
    """Strategy used to produce the chunks of a document."""

    # Outline-driven: chunks carry their hierarchical breadcrumb.
    HIERARCHICAL = "hierarchical"

    # Fixed-window fallback for documents without a reliable
    # hierarchy (OutlineSource.FALLBACK).
    FLAT = "flat"


class ChunkKind(StrEnum):
    """Nature of a single chunk."""

    # Chunks that precede the first heading of a structured document.
    PREAMBLE = "preamble"

    # A piece of one outline section.
    SECTION = "section"

    # A sliding window over an unstructured document.
    WINDOW = "window"


@dataclass(slots=True)
class DocumentChunk:
    """One retrievable unit of a document.

    Invariants guaranteed by the chunker:

        * `index` values are sequential and start at 0.
        * `text` is stripped and non-empty.
        * 0 < len(text) <= max_chunk_chars.
        * page_start <= page_end, both are 1-based and within
          the source document.
        * `section_path` is empty only for preamble/window chunks.
    """

    index: int

    kind: ChunkKind

    text: str

    page_start: int

    page_end: int

    # Breadcrumb of ancestor headings including the owning section,
    # e.g. ("Introduction", "Background"). Empty for flat windows.
    section_path: tuple[str, ...] = ()

    # Immediate heading title/level when kind == SECTION.
    heading_title: str | None = None
    heading_level: int | None = None

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def breadcrumb(self) -> str:
        """Rendered breadcrumb, e.g. 'Introduction > Background'."""

        return " > ".join(self.section_path)


@dataclass(slots=True)
class ChunkingStats:
    """Observability counters for one chunking run."""

    strategy: ChunkingStrategy

    chunk_count: int = 0

    section_count: int = 0

    empty_section_count: int = 0

    oversized_split_count: int = 0

    source_element_count: int = 0
    source_character_count: int = 0
    chunk_character_count: int = 0

    @property
    def character_ratio(self) -> float:
        """Chunk/source character ratio, capped at 1 for overlapping windows."""
        if self.source_character_count <= 0:
            return 0.0
        return min(1.0, self.chunk_character_count / self.source_character_count)

    def as_dict(self) -> dict[str, int | str]:
        return {
            "strategy": self.strategy.value,
            "chunk_count": self.chunk_count,
            "section_count": self.section_count,
            "empty_section_count": self.empty_section_count,
            "oversized_split_count": self.oversized_split_count,
            "source_element_count": self.source_element_count,
            "source_character_count": self.source_character_count,
            "chunk_character_count": self.chunk_character_count,
            "character_ratio": round(self.character_ratio, 4),
        }


@dataclass(slots=True)
class ChunkingResult:
    """Outcome of chunking one parsed document."""

    chunks: list[DocumentChunk] = field(default_factory=list)

    stats: ChunkingStats | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def __iter__(self):
        return iter(self.chunks)
