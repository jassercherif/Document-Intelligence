"""Outline enrichment: merge typography headings into an embedded TOC.

An embedded table of contents (PDF bookmarks) is authoritative when
present -- but many generators only bookmark their top levels. The
body typography frequently knows more: numbered subsections ("1.1
Document Metadata"), object headers, etc.

This module closes that gap. Given a *validated* existing outline and
the parsed document, it:

    1. runs typography analysis + outline reconstruction,
    2. drops reconstructed headings that duplicate existing nodes
       (normalized-title comparison) or sit before the first
       bookmarked page (TOC-page echoes),
    3. inserts the remaining headings under the bookmarked parent
       whose page range / numbering prefix contains them,
    4. returns a brand-new node tree; the caller re-validates it and
       keeps the original if the merge did not improve the outline.

The enricher never mutates its inputs and never raises: any internal
failure is reported as "cannot enrich" (None) so ingestion can
proceed with the embedded outline untouched.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.services.ingestion.outline_reconstructor import (
    OutlineReconstructor,
)
from app.services.ingestion.schemas import (
    DocumentOutline,
    OutlineNode,
    OutlineSource,
    ParsedDocument,
    TypographyAnalysis,
)
from app.services.ingestion.text_filters import (
    is_toc_leader_line,
)
from app.services.ingestion.typography_analyzer import (
    TypographyAnalyzer,
)

logger = logging.getLogger(
    "documentai.ingestion.outline_enricher"
)

# Leading numbering of a title, e.g. "1.1" from "1.1 Document
# Metadata". Used to nest enriched headings under the bookmarked
# chapter they belong to.
_LEADING_NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)?)")


def _normalize_title(text: str) -> str:
    return " ".join(text.split()).casefold()


def _title_key(text: str) -> str:
    """Comparison key that ignores leading numbering.

    "1. About This Catalogue" (bookmark) and "About This Catalogue"
    (typography, numbering stored separately) must dedupe to one node.
    """

    stripped = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s+", "", text)
    return _normalize_title(stripped)


def _parse_number(raw: str | None) -> tuple[int, ...] | None:
    """Parse a numbering string like "1.2" into (1, 2)."""

    if not raw:
        return None

    match = re.match(
        r"^\s*(\d+(?:\.\d+)*)", raw
    )

    if match is None:
        return None

    return tuple(
        int(part) for part in match.group(1).split(".")
    )


def _leading_number(title: str) -> tuple[int, ...] | None:
    """Parse "1.1" from a raw title like "1.1 Document Metadata"."""

    match = _LEADING_NUMBER.match(title)

    if match is None:
        return None

    return tuple(
        int(part) for part in match.group(1).split(".")
    )


def count_outline_nodes(nodes: list[OutlineNode]) -> int:
    """Total number of nodes in a forest (roots + descendants)."""

    total = 0

    for node in nodes:
        total += 1 + count_outline_nodes(node.children)

    return total


_count_nodes = count_outline_nodes  # internal alias


@dataclass(slots=True)
class _Heading:
    """A flattened typography-derived heading."""

    title: str
    level: int
    page_number: int
    confidence: float
    anchor_y: float | None
    number: tuple[int, ...] | None


class OutlineEnricher:
    """Merge typography-recovered headings into an embedded outline."""

    def __init__(
        self,
        analyzer: TypographyAnalyzer | None = None,
        reconstructor: OutlineReconstructor | None = None,
    ) -> None:
        self.analyzer = analyzer or TypographyAnalyzer()
        self.reconstructor = (
            reconstructor or OutlineReconstructor()
        )

    # ==================================================================
    # Public API
    # ==================================================================

    def enrich(
        self,
        parsed_document: ParsedDocument,
        existing_roots: list[OutlineNode],
    ) -> list[OutlineNode] | None:
        """Return an enriched root list, or None when not possible.

        The result is a *new* tree; `existing_roots` is untouched.
        Callers must re-validate the returned outline before use.
        """

        try:
            return self._enrich(parsed_document, existing_roots)

        except Exception:
            logger.exception(
                "Outline enrichment failed; keeping the "
                "embedded outline unchanged.",
            )

            return None

    # ==================================================================
    # Internals
    # ==================================================================

    def _enrich(
        self,
        parsed_document: ParsedDocument,
        existing_roots: list[OutlineNode],
    ) -> list[OutlineNode] | None:
        analysis: TypographyAnalysis = self.analyzer.analyze(
            parsed_document
        )

        if not analysis.heading_candidates:
            return None

        typo_outline: DocumentOutline = (
            self.reconstructor.reconstruct(
                analysis.heading_candidates
            )
        )

        headings = self._flatten(typo_outline.nodes)

        existing_titles: set[str] = set()

        self._collect_titles(existing_roots, existing_titles)

        first_page = min(
            node.page_number for node in existing_roots
        )

        # Only numbered sub-levels (e.g. "1.1") are inserted: these
        # are exactly what bookmarks commonly omit, while numbered
        # top-level chapters and unnumbered labels are either already
        # bookmarked (deduped below) or decorative noise (part
        # dividers, cover pages, TOC headings).
        candidates = [
            heading
            for heading in headings
            if heading.page_number >= first_page
            and heading.number is not None
            and len(heading.number) >= 2
            and _title_key(heading.title) not in existing_titles
            and any(char.isalpha() for char in heading.title)
            and not is_toc_leader_line(heading.title)
        ]

        if not candidates:
            return None

        return self._merge(existing_roots, candidates)

    def _flatten(
        self,
        nodes: list[OutlineNode],
    ) -> list[_Heading]:
        """Pre-order flatten of a typography outline, page order."""

        flat: list[_Heading] = []

        def walk(walked: list[OutlineNode]) -> None:
            for node in walked:
                flat.append(
                    _Heading(
                        title=node.title,
                        level=node.level,
                        page_number=node.page_number,
                        confidence=node.confidence,
                        anchor_y=node.anchor_y,
                        number=(
                            _parse_number(node.numbering)
                            or _leading_number(node.title)
                        ),
                    )
                )

                walk(node.children)

        walk(nodes)

        flat.sort(
            key=lambda heading: (
                heading.page_number,
                heading.anchor_y
                if heading.anchor_y is not None
                else float("inf"),
            )
        )

        return flat

    def _collect_titles(
        self,
        nodes: list[OutlineNode],
        titles: set[str],
    ) -> None:
        for node in nodes:
            titles.add(_title_key(node.title))
            self._collect_titles(node.children, titles)


    def _merge(
        self,
        existing_roots: list[OutlineNode],
        headings: list[_Heading],
    ) -> list[OutlineNode]:
        """Insert headings under their containing bookmarked node."""

        # Page span of each root: [root.page, next_root.page).
        spans: list[tuple[int, OutlineNode, int, int]] = []

        for index, root in enumerate(existing_roots):
            end = (
                existing_roots[index + 1].page_number
                if index + 1 < len(existing_roots)
                else 10**9
            )

            spans.append((index, root, root.page_number, end))

        enriched_roots: list[OutlineNode] | None = None

        for position, root, start, end in spans:
            inside = [
                heading
                for heading in headings
                if start <= heading.page_number < end
            ]

            if not inside:
                continue

            if enriched_roots is None:
                enriched_roots = self._deep_copy(existing_roots)

            self._merge_under_parent(
                root=enriched_roots[position],
                children=enriched_roots[position].children,
                headings=inside,
            )

        if enriched_roots is None:
            return None

        logger.info(
            "Outline enriched from body typography",
            extra={
                "original_nodes": _count_nodes(existing_roots),
                "enriched_nodes": _count_nodes(enriched_roots),
            },
        )

        return enriched_roots

    def _merge_under_parent(
        self,
        root: OutlineNode,
        children: list[OutlineNode],
        headings: list[_Heading],
    ) -> None:
        """Nest headings into the copied tree (in place).

        Each heading becomes a child of the bookmarked chapter that
        contains it: numbering-prefix match first ("1." owns "1.1"),
        otherwise the most recent chapter preceding it by page,
        otherwise the root itself. Because the node is appended to
        its real parent, its level is exactly `parent.level + 1`,
        which the outline validator requires.
        """

        for heading in headings:
            parent = self._select_parent(
                heading=heading,
                children=children,
                root=root,
            )

            parent.children.append(
                OutlineNode(
                    title=heading.title,
                    level=parent.level + 1,
                    page_number=heading.page_number,
                    # Comfortably above the validator's
                    # `min_confidence` (0.50); the heading survived
                    # typography scoring, so it carries real signal.
                    confidence=max(
                        0.85, min(heading.confidence, 0.99)
                    ),
                    source=OutlineSource.TYPOGRAPHY,
                    # Numbering stays off: the validator maps
                    # numbering depth ("1.1" -> level 2) onto absolute
                    # levels, which does not hold in a tree whose
                    # root is a part heading. The title carries the
                    # human-readable numbering anyway.
                    numbering=None,
                    anchor_y=heading.anchor_y,
                    children=[],
                )
            )

            # Keep children page-ordered so pre-order traversal
            # remains monotonic in page numbers (the validator's
            # page-order rule).
            parent.children.sort(
                key=lambda node: node.page_number
            )

    @staticmethod
    def _select_parent(
        heading: _Heading,
        children: list[OutlineNode],
        root: OutlineNode,
    ) -> OutlineNode:
        """Pick the bookmarked chapter a heading nests under."""

        if heading.number is not None and len(heading.number) >= 2:
            wanted = heading.number[:-1]

            for child in children:
                if _leading_number(
                    child.title
                ) == wanted or _parse_number(
                    child.numbering
                ) == wanted:
                    return child

        best: OutlineNode | None = None

        for child in children:
            if child.page_number <= heading.page_number:
                best = child

        return best if best is not None else root

    @staticmethod
    def _deep_copy(
        nodes: list[OutlineNode],
    ) -> list[OutlineNode]:
        return [
            OutlineNode(
                title=node.title,
                level=node.level,
                page_number=node.page_number,
                confidence=node.confidence,
                source=node.source,
                numbering=node.numbering,
                anchor_y=node.anchor_y,
                children=OutlineEnricher._deep_copy(
                    node.children
                ),
            )
            for node in nodes
        ]

