"""Document chunking.

Turns a `ParsedDocument` plus its acquired outline into retrievable
`DocumentChunk` units. This is the bridge between ingestion and
retrieval:

    ParsedDocument + IngestionOutlineResult
          |
          v
    DocumentChunker (facade)
          |
          +-- outline accepted --> HierarchicalChunker
          |       chunks carry their breadcrumb section path and
          |       power table-of-contents navigation.
          |
          +-- fallback outline --> FlatChunker
                  sliding windows over raw text; the retrieval
                  layer must route these documents to hybrid
                  BM25 + vector search instead of hierarchical
                  navigation.

Design notes:

    * Elements are consumed in reading order (pages ascending;
      within a page, parser order). The chunker never reorders
      content across sections.

    * A heading owns every element from its anchor up to the next
      heading's anchor, where "next" is the next node in pre-order
      traversal of the outline tree -- i.e. document order.

    * Anchoring an outline node to the element stream:

        1. Typography-derived nodes carry `anchor_y`; the first
           element on the same page at that vertical position is
           used.
        2. Otherwise (embedded-TOC nodes), the first element whose
           normalized text equals the node title is used.
        3. Otherwise, the first element on or after the node page.
        4. Otherwise, the current cursor (degenerate but safe).

      Anchors are monotonically non-decreasing; a section whose
      slice is empty is reported in stats rather than silently
      dropped.

    * Oversized single elements are hard-split at whitespace
      boundaries; every chunk respects max_chunk_chars.

This module performs no I/O and calls no model.
"""

from __future__ import annotations

import bisect
import logging
from dataclasses import dataclass, replace

from app.services.ingestion.chunk_schemas import (
    ChunkKind,
    ChunkingResult,
    ChunkingStats,
    ChunkingStrategy,
    DocumentChunk,
)
from app.services.ingestion.schemas import (
    DocumentOutline,
    IngestionOutlineResult,
    OutlineNode,
    OutlineSource,
    ParsedDocument,
    TextElement,
)
from app.services.ingestion.text_filters import (
    is_toc_leader_line,
    strip_toc_leaders,
)

logger = logging.getLogger(
    "documentai.ingestion.chunker"
)


def _validate_window_config(
    target_chunk_chars: int,
    max_chunk_chars: int,
) -> None:
    if target_chunk_chars <= 0:
        raise ValueError(
            "target_chunk_chars must be positive."
        )

    if max_chunk_chars < target_chunk_chars:
        raise ValueError(
            "max_chunk_chars must be >= target_chunk_chars."
        )


@dataclass(slots=True, frozen=True)
class HierarchicalChunkerConfig:
    """Tuning knobs for outline-driven chunking."""

    # Chunks are flushed once they grow beyond this size.
    target_chunk_chars: int = 1600

    # Hard ceiling. A chunk may only exceed `target` by the size of
    # one element, and never this value.
    max_chunk_chars: int = 2400

    # A trailing remainder smaller than this is merged into the
    # section's previous chunk instead of becoming a tiny orphan.
    min_tail_chars: int = 120

    def __post_init__(self) -> None:
        _validate_window_config(
            self.target_chunk_chars,
            self.max_chunk_chars,
        )

        if self.min_tail_chars < 0:
            raise ValueError(
                "min_tail_chars must be >= 0."
            )


@dataclass(slots=True, frozen=True)
class FlatChunkerConfig:
    """Tuning knobs for fixed-window chunking."""

    # Nominal window size.
    target_chunk_chars: int = 1600

    # Windows are cut back to the last whitespace before this hard
    # ceiling when no natural boundary exists.
    max_chunk_chars: int = 2400

    # Consecutive windows share this many characters so that
    # sentences cut at a boundary remain recoverable.
    overlap_chars: int = 200

    def __post_init__(self) -> None:
        _validate_window_config(
            self.target_chunk_chars,
            self.max_chunk_chars,
        )

        if not 0 <= self.overlap_chars < (
            self.target_chunk_chars
        ):
            raise ValueError(
                "overlap_chars must be in "
                "[0, target_chunk_chars)."
            )


@dataclass(slots=True)
class _Section:
    """One flattened outline entry with its breadcrumb path."""

    node: OutlineNode

    # Ancestor titles including the node's own title.
    path: tuple[str, ...]


class HierarchicalChunker:
    """Outline-driven chunker producing breadcrumb-addressed chunks."""

    def __init__(
        self,
        config: HierarchicalChunkerConfig | None = None,
    ) -> None:
        self.config = config or HierarchicalChunkerConfig()

    def chunk(
        self,
        parsed_document: ParsedDocument,
        outline: DocumentOutline,
    ) -> ChunkingResult:
        """Chunk a parsed document along its validated outline."""

        elements = _flatten_elements(parsed_document)

        sections = self._flatten_sections(outline.nodes)

        stats = ChunkingStats(
            strategy=ChunkingStrategy.HIERARCHICAL,
            section_count=len(sections),
            source_element_count=len(elements),
            source_character_count=sum(len(e.text.strip()) for e in elements),
        )

        chunks: list[DocumentChunk] = []

        anchors = self._anchor_sections(
            sections=sections,
            elements=elements,
        )

        # Content preceding the first heading.
        preamble_end = (
            anchors[0] if anchors else len(elements)
        )

        oversized = self._compose(
            elements=elements[:preamble_end],
            path=(),
            kind=ChunkKind.PREAMBLE,
            heading_title=None,
            heading_level=None,
            chunks=chunks,
        )

        stats.oversized_split_count += oversized

        empty_sections = 0

        for position, section in enumerate(sections):
            start = anchors[position]

            end = (
                anchors[position + 1]
                if position + 1 < len(sections)
                else len(elements)
            )

            if end <= start:
                empty_sections += 1

                continue

            oversized = self._compose(
                elements=elements[start:end],
                path=section.path,
                kind=ChunkKind.SECTION,
                heading_title=section.node.title,
                heading_level=section.node.level,
                chunks=chunks,
            )

            stats.oversized_split_count += oversized

        stats.empty_section_count = empty_sections
        stats.chunk_count = len(chunks)
        stats.chunk_character_count = sum(chunk.char_count for chunk in chunks)

        logger.info(
            "Hierarchical chunking completed",
            extra={
                **stats.as_dict(),
                "element_count": len(elements),
            },
        )

        return ChunkingResult(
            chunks=chunks,
            stats=stats,
        )

    # ==================================================================
    # Sections
    # ==================================================================

    def _flatten_sections(
        self,
        nodes: list[OutlineNode],
    ) -> list[_Section]:
        """Pre-order traversal preserving document order."""

        sections: list[_Section] = []

        stack: list[tuple[OutlineNode, tuple[str, ...]]] = [
            (node, ()) for node in reversed(nodes)
        ]

        while stack:
            node, parent_path = stack.pop()

            path = parent_path + (node.title,)

            sections.append(
                _Section(node=node, path=path)
            )

            for child in reversed(node.children):
                stack.append((child, path))

        return sections

    def _anchor_sections(
        self,
        sections: list[_Section],
        elements: list[TextElement],
    ) -> list[int]:
        """Locate each section's first element index.

        Anchors are monotonically non-decreasing: a heading can
        never steal content that precedes an earlier heading.
        """

        anchors: list[int] = []

        cursor = 0

        for section in sections:
            anchor = self._anchor_node(
                node=section.node,
                elements=elements,
                cursor=cursor,
            )

            anchors.append(anchor)

            cursor = anchor

        return anchors

    def _anchor_node(
        self,
        node: OutlineNode,
        elements: list[TextElement],
        cursor: int,
    ) -> int:
        """Resolve one node's anchor index (see module docstring)."""

        # 1. Typography anchor: same page, same vertical position.
        if node.anchor_y is not None:
            target_y = round(node.anchor_y, 1)

            for index in range(cursor, len(elements)):
                element = elements[index]

                if element.page_number > node.page_number:
                    break

                if element.page_number < node.page_number:
                    continue

                if round(element.y or 0.0, 1) == target_y:
                    return index

        normalized_title = _normalize_text(node.title)

        # 2. Exact text match. Documents routinely repeat section
        #    titles inside their own table of contents (which sits on
        #    an *earlier* page than the real heading) and in body
        #    cross-references (which sit on *later* pages), so matching
        #    is restricted to the node's own page. A TOC copy of the
        #    title can no longer capture the anchor and replace the
        #    section body with dot-leader noise, and a later prose
        #    mention of the title can no longer push the anchor past
        #    the real heading.
        if normalized_title:
            for index in range(cursor, len(elements)):
                element = elements[index]

                if element.page_number > node.page_number:
                    break

                if element.page_number < node.page_number:
                    continue

                if (
                    _normalize_text(element.text)
                    == normalized_title
                ):
                    return index

            # 2b. Containment match on the node's own page. The
            #     typography reconstructor strips leading numbering
            #     ("1.1 Document Metadata" -> "Document Metadata"),
            #     so the element text may carry a prefix.
            for index in range(cursor, len(elements)):
                element = elements[index]

                if element.page_number > node.page_number:
                    break

                if element.page_number < node.page_number:
                    continue

                element_text = _normalize_text(element.text)

                if element_text.endswith(normalized_title) and (
                    len(normalized_title) >= 4
                ):
                    return index

        # 3. First element on or after the node's page.
        for index in range(cursor, len(elements)):
            if (
                elements[index].page_number
                >= node.page_number
            ):
                return index

        # 4. Degenerate: end of stream already reached.
        return cursor

    # ==================================================================
    # Composition
    # ==================================================================

    def _compose(
        self,
        elements: list[TextElement],
        path: tuple[str, ...],
        kind: ChunkKind,
        heading_title: str | None,
        heading_level: int | None,
        chunks: list[DocumentChunk],
    ) -> int:
        """Merge elements into chunks appended to `chunks`.

        Returns:
            Number of oversized hard-splits performed.
        """

        oversized_splits = 0

        section_first_chunk_index = len(chunks)

        buffer_texts: list[str] = []
        buffer_length = 0
        buffer_pages: set[int] = set()

        def flush() -> None:
            nonlocal buffer_texts, buffer_length, buffer_pages

            if not buffer_texts:
                return

            text = " ".join(buffer_texts).strip()

            if not text:
                buffer_texts = []
                buffer_length = 0
                buffer_pages = set()

                return

            chunks.append(
                DocumentChunk(
                    index=len(chunks),
                    kind=kind,
                    text=text,
                    page_start=min(buffer_pages),
                    page_end=max(buffer_pages),
                    section_path=path,
                    heading_title=heading_title,
                    heading_level=heading_level,
                )
            )

            buffer_texts = []
            buffer_length = 0
            buffer_pages = set()

        for element in elements:
            text = element.text.strip()

            if not text:
                continue

            # Hard-split pathological single elements.
            while len(text) > self.config.max_chunk_chars:
                flush()

                cut = self._find_cut(
                    text,
                    self.config.max_chunk_chars,
                )

                piece = text[:cut].rstrip()

                text = text[cut:].lstrip()

                if piece:
                    chunks.append(
                        DocumentChunk(
                            index=len(chunks),
                            kind=kind,
                            text=piece,
                            page_start=element.page_number,
                            page_end=element.page_number,
                            section_path=path,
                            heading_title=heading_title,
                            heading_level=heading_level,
                        )
                    )

                    oversized_splits += 1

            if not text:
                continue

            projected = (
                buffer_length
                + (1 if buffer_texts else 0)
                + len(text)
            )

            if (
                buffer_texts
                and projected > self.config.max_chunk_chars
            ):
                flush()

            buffer_texts.append(text)

            buffer_length = len(" ".join(buffer_texts))

            buffer_pages.add(element.page_number)

            if buffer_length >= self.config.target_chunk_chars:
                flush()

        # Merge a tiny tail into *this section's* previous chunk when
        # possible; otherwise flush it as its own chunk.
        if buffer_texts:
            tail_text = " ".join(buffer_texts).strip()

            can_merge = (
                tail_text
                and len(tail_text)
                < self.config.min_tail_chars
                and len(chunks) > section_first_chunk_index
                and chunks[-1].char_count + len(tail_text) + 1
                <= self.config.max_chunk_chars
            )

            if can_merge:
                previous = chunks[-1]

                merged_text = (
                    f"{previous.text} {tail_text}"
                )

                chunks[-1] = DocumentChunk(
                    index=previous.index,
                    kind=previous.kind,
                    text=merged_text,
                    page_start=previous.page_start,
                    page_end=max(
                        previous.page_end,
                        max(buffer_pages),
                    ),
                    section_path=previous.section_path,
                    heading_title=(
                        previous.heading_title
                    ),
                    heading_level=(
                        previous.heading_level
                    ),
                )

            else:
                flush()

        return oversized_splits

    @staticmethod
    def _find_cut(
        text: str,
        limit: int,
    ) -> int:
        """Best split point at or before `limit`.

        Prefers whitespace; falls back to a hard character cut for
        pathological strings without any space.
        """

        cut = text.rfind(" ", 0, limit)

        if cut > limit // 2:
            return cut

        return limit


class FlatChunker:
    """Sliding-window chunker for documents without hierarchy."""

    def __init__(
        self,
        config: FlatChunkerConfig | None = None,
    ) -> None:
        self.config = config or FlatChunkerConfig()

    def chunk(
        self,
        parsed_document: ParsedDocument,
    ) -> ChunkingResult:
        """Chunk all document text into overlapping windows."""

        full_text, segment_starts, segment_pages = (
            self._concatenate(parsed_document)
        )

        source_elements = _flatten_elements(parsed_document)
        stats = ChunkingStats(
            strategy=ChunkingStrategy.FLAT,
            source_element_count=len(source_elements),
            source_character_count=sum(len(e.text.strip()) for e in source_elements),
        )

        chunks: list[DocumentChunk] = []

        if not full_text:
            stats.chunk_count = 0

            return ChunkingResult(
                chunks=chunks,
                stats=stats,
            )

        position = 0

        while position < len(full_text):
            end = min(
                position + self.config.target_chunk_chars,
                len(full_text),
            )

            # Cut back to whitespace for whole-word windows, but
            # only if the result stays usefully large.
            if end < len(full_text):
                whitespace = full_text.rfind(" ", position, end)

                if (
                    whitespace
                    > position
                    + self.config.target_chunk_chars // 2
                ):
                    end = whitespace

            window_text = full_text[
                position:end
            ].strip()

            if window_text:
                page_start = self._page_at(
                    position,
                    segment_starts,
                    segment_pages,
                )

                page_end = self._page_at(
                    max(end - 1, position),
                    segment_starts,
                    segment_pages,
                )

                chunks.append(
                    DocumentChunk(
                        index=len(chunks),
                        kind=ChunkKind.WINDOW,
                        text=window_text,
                        page_start=page_start,
                        page_end=page_end,
                    )
                )

            if end >= len(full_text):
                break

            next_position = (
                end - self.config.overlap_chars
            )

            # Guarantee forward progress even in pathological
            # configurations.
            if next_position <= position:
                next_position = end

            position = next_position

        stats.chunk_count = len(chunks)
        stats.chunk_character_count = sum(chunk.char_count for chunk in chunks)

        logger.info(
            "Flat chunking completed",
            extra={
                **stats.as_dict(),
                "char_count": len(full_text),
            },
        )

        return ChunkingResult(
            chunks=chunks,
            stats=stats,
        )

    # ==================================================================
    # Concatenation with page mapping
    # ==================================================================

    def _concatenate(
        self,
        parsed_document: ParsedDocument,
    ) -> tuple[str, list[int], list[int]]:
        """Concatenate body text tracking per-segment offsets.

        Returns:
            Tuple of (full_text, segment_start_offsets,
            segment_pages). Segment i occupies
            [segment_starts[i], segment_starts[i + 1]) in
            `full_text`.
        """

        pieces: list[str] = []

        segment_starts: list[int] = []
        segment_pages: list[int] = []

        length = 0

        for element in _flatten_elements(
            parsed_document
        ):
            text = element.text.strip()

            if not text:
                continue

            if pieces:
                separator = " "

                pieces.append(separator)

                length += len(separator)

            # Element i occupies [starts[i], starts[i + 1]) in the
            # joined text (the last one runs to the end).
            segment_starts.append(length)

            segment_pages.append(element.page_number)

            pieces.append(text)

            length += len(text)

        return "".join(pieces), segment_starts, segment_pages

    @staticmethod
    def _page_at(
        offset: int,
        segment_starts: list[int],
        segment_pages: list[int],
    ) -> int:
        """Resolve the page number owning `offset`."""

        if not segment_pages:
            return 1

        index = bisect.bisect_right(
            segment_starts,
            offset,
        ) - 1

        index = max(0, min(index, len(segment_pages) - 1))

        return segment_pages[index]


class DocumentChunker:
    """Facade choosing the strategy from the outline outcome."""

    def __init__(
        self,
        hierarchical_config: HierarchicalChunkerConfig
        | None = None,
        flat_config: FlatChunkerConfig | None = None,
    ) -> None:
        self.hierarchical_chunker = HierarchicalChunker(
            hierarchical_config
        )

        self.flat_chunker = FlatChunker(flat_config)

    def chunk(
        self,
        parsed_document: ParsedDocument,
        outline_result: IngestionOutlineResult,
    ) -> ChunkingResult:
        """Chunk according to the outline acquisition outcome."""

        outline = outline_result.outline

        structured = (
            outline_result.succeeded
            and outline.source != OutlineSource.FALLBACK
            and bool(outline.nodes)
        )

        if structured:
            return self.hierarchical_chunker.chunk(
                parsed_document=parsed_document,
                outline=outline,
            )

        return self.flat_chunker.chunk(parsed_document)


# ======================================================================
# Helpers shared by both strategies
# ======================================================================


def _flatten_elements(
    parsed_document: ParsedDocument,
) -> list[TextElement]:
    """All non-empty text elements in reading order.

    Table-of-contents leader lines (``.  .  .  .  .``) are dropped and
    leader runs attached to real text are stripped: they carry no
    semantic content and would otherwise pollute the retrieval index.
    """

    elements: list[TextElement] = []

    for page in parsed_document.pages:
        for element in page.elements:
            text = element.text.strip()

            if not text:
                continue

            if is_toc_leader_line(text):
                continue

            cleaned = strip_toc_leaders(text)

            if cleaned != text:
                element = replace(element, text=cleaned)

            elements.append(element)

    return elements


def _normalize_text(text: str) -> str:
    """Whitespace-normalized comparison form."""

    return " ".join(text.split()).casefold()
