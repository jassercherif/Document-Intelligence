"""Document outline reconstruction.

This module converts heading candidates into a hierarchical outline.

Strategy:

    Heading candidates
          ↓
    detect numbering
          ↓
    estimate hierarchy level
          ↓
    build parent/child relationships
          ↓
    DocumentOutline

This module does not perform validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from app.services.ingestion.schemas import (
    DocumentOutline,
    HeadingCandidate,
    OutlineNode,
    OutlineSource,
)


@dataclass(slots=True, frozen=True)
class NumberingInfo:
    """Parsed numbering information."""

    raw: str
    level: int
    components: tuple[int, ...]


class OutlineReconstructor:
    """Reconstruct a hierarchical document outline."""

    # Common numbering patterns:
    #
    # 1. Introduction
    # 1.1 Background
    # 1.1.1 Details
    #
    # We intentionally keep this conservative.
    NUMBERING_PATTERN = re.compile(
        r"^\s*"
        r"(?P<number>"
        r"\d+(?:\.\d+)*"
        r")"
        r"(?:[.)])?"
        r"\s+"
        r"(?P<title>.+?)"
        r"\s*$"
    )

    MAX_LEVEL = 10

    # Two heading candidates on the same page whose y-coordinates
    # differ by no more than this (in PDF points) are treated as the
    # same visual line and merged into one heading.
    MAX_SAME_LINE_Y_GAP = 2.0

    # A retry must not be allowed to collapse the outline into
    # something meaningless.
    MIN_MAX_LEVEL = 2

    def __init__(
        self,
        max_level: int = MAX_LEVEL,
    ) -> None:
        """Create an outline reconstructor.

        Args:
            max_level:
                Hard cap on hierarchy depth. Exposed as a constructor
                parameter so the ingestion recovery loop can retry
                with a shallower cap when validation reports excessive
                depth or level jumps.
        """

        if max_level < self.MIN_MAX_LEVEL:
            raise ValueError(
                f"max_level must be >= {self.MIN_MAX_LEVEL}, "
                f"got {max_level}."
            )

        self.max_level = max_level

    def reconstruct(
        self,
        candidates: list[HeadingCandidate],
    ) -> DocumentOutline:
        """Build a document hierarchy from heading candidates."""

        if not candidates:
            return DocumentOutline(
                nodes=[],
                source=OutlineSource.TYPOGRAPHY,
                confidence=0.0,
                is_valid=False,
            )

        ordered_candidates = sorted(
            candidates,
            key=lambda candidate: (
                candidate.element.page_number,
                candidate.element.y
                if candidate.element.y is not None
                else float("inf"),
            ),
        )

        ordered_candidates = self._merge_same_line_candidates(
            ordered_candidates
        )

        level_by_style = self._infer_relative_levels(
            ordered_candidates
        )

        nodes = self._build_nodes(
            ordered_candidates,
            level_by_style,
        )

        confidence = self._calculate_confidence(
            ordered_candidates
        )

        return DocumentOutline(
            nodes=nodes,
            source=OutlineSource.TYPOGRAPHY,
            confidence=confidence,
            is_valid=False,
        )

    # ==================================================================
    # Same-line merging
    # ==================================================================

    @classmethod
    def _merge_same_line_candidates(
        cls,
        candidates: list[HeadingCandidate],
    ) -> list[HeadingCandidate]:
        """Merge heading candidates that sit on the same visual line.

        A single heading is sometimes split across multiple text runs
        by the PDF's internal formatting boundaries -- a name header
        ("JASSER" + "CHERIF") or a two-word section title
        ("TECHNICAL" + "SKILLS") rendered as two separate spans.
        Left unmerged, each half becomes its own sibling node,
        fragmenting one heading into two, double-counting it in
        confidence/rarity scoring, and pushing unrelated headings
        deeper than they should be. Candidates are merged only when
        they share a page and an (approximately) identical
        y-coordinate, in reading order -- never across a page or a
        real vertical gap, so an unrelated heading two lines later is
        never absorbed.
        """

        merged: list[HeadingCandidate] = []

        for candidate in candidates:
            element = candidate.element

            if merged:
                previous = merged[-1]
                prev_element = previous.element

                same_line = (
                    prev_element.page_number
                    == element.page_number
                    and prev_element.y is not None
                    and element.y is not None
                    and abs(prev_element.y - element.y)
                    <= cls.MAX_SAME_LINE_Y_GAP
                )

                if same_line:
                    merged_text = " ".join(
                        (
                            prev_element.text,
                            element.text,
                        )
                    ).strip()

                    merged[-1] = HeadingCandidate(
                        element=replace(
                            prev_element,
                            text=merged_text,
                        ),
                        score=max(
                            previous.score,
                            candidate.score,
                        ),
                        reasons=sorted(
                            set(previous.reasons)
                            | set(candidate.reasons)
                        ),
                    )
                    continue

            merged.append(
                HeadingCandidate(
                    element=element,
                    score=candidate.score,
                    reasons=list(candidate.reasons),
                )
            )

        return merged

    # ==================================================================
    # Node construction
    # ==================================================================

    def _build_nodes(
        self,
        candidates: list[HeadingCandidate],
        level_by_style: dict[tuple[float, bool], int],
    ) -> list[OutlineNode]:
        """Convert heading candidates into a hierarchy."""

        roots: list[OutlineNode] = []

        # Stack contains the most recent node at each level.
        #
        # Example:
        #
        # level 1 → Chapter
        # level 2 → Section
        # level 3 → Subsection
        #
        stack: list[OutlineNode] = []

        for candidate in candidates:
            element = candidate.element

            numbering = self._extract_numbering(
                element.text
            )

            level = self._determine_level(
                candidate,
                numbering,
                level_by_style,
            )

            title = self._clean_title(
                element.text
            )

            node = OutlineNode(
                title=title,
                level=level,
                page_number=element.page_number,
                confidence=candidate.score,
                source=OutlineSource.TYPOGRAPHY,
                numbering=(
                    numbering.raw
                    if numbering
                    else None
                ),
                anchor_y=element.y,
            )

            # Remove nodes from deeper levels.
            while (
                stack
                and stack[-1].level >= level
            ):
                stack.pop()

            if not stack:
                roots.append(node)

            else:
                parent = stack[-1]
                parent.children.append(node)

            stack.append(node)

        return roots

    # ==================================================================
    # Level inference
    # ==================================================================

    def _determine_level(
        self,
        candidate: HeadingCandidate,
        numbering: NumberingInfo | None,
        level_by_style: dict[tuple[float, bool], int],
    ) -> int:
        """Determine heading hierarchy level.

        Numbering takes precedence because it is generally a stronger
        structural signal than typography.

        If numbering is unavailable, the level comes from
        `level_by_style`, which ranks this *specific* document's
        heading styles against each other rather than against a
        fixed, textbook-style scale.
        """

        if numbering is not None:
            return min(
                numbering.level,
                self.max_level,
            )

        style = self._style_key(
            candidate.element
        )

        return level_by_style.get(
            style,
            self.max_level,
        )

    @staticmethod
    def _style_key(
        element,
    ) -> tuple[float, bool]:
        """Coarse emphasis key used to rank unnumbered headings.

        Two elements share a level exactly when they share both
        font size and boldness -- deliberately coarse, since finer
        distinctions (font family, italics) are noisy signals of
        hierarchy depth on their own.
        """

        font_size = (
            round(element.font_size, 1)
            if element.font_size is not None
            else 0.0
        )

        return (font_size, bool(element.bold))

    def _infer_relative_levels(
        self,
        candidates: list[HeadingCandidate],
    ) -> dict[tuple[float, bool], int]:
        """Rank unnumbered heading styles against each other.

        Fixed, textbook-style thresholds ("bold and >= 20pt is a
        top-level heading") silently misclassify any document that
        doesn't format its top headings that way -- which is most of
        them: resumes, minimalist templates, anything exported from
        a tool that keeps section labels at (or near) body size and
        relies on casing or spacing instead of a large bold font.

        That matters beyond cosmetics: a root heading whose inferred
        level isn't 1 fails validation with `INVALID_LEVEL`, an error
        the recovery loop has no parameter to correct (it can only
        lower the heading-candidate threshold or cap depth), so
        getting the *top* level wrong here silently forces every such
        document into flat fallback no matter how well candidates
        were detected.

        Ranking styles relative to each other -- largest/boldest
        first -- rather than against a fixed scale means whichever
        style is strongest in *this* document becomes level 1, which
        is always valid.
        """

        unnumbered_styles = {
            self._style_key(candidate.element)
            for candidate in candidates
            if self._extract_numbering(
                candidate.element.text
            )
            is None
        }

        ordered_styles = sorted(
            unnumbered_styles,
            key=lambda style: (
                -style[0],
                not style[1],
            ),
        )

        return {
            style: min(rank + 1, self.max_level)
            for rank, style in enumerate(ordered_styles)
        }

    # ==================================================================
    # Numbering
    # ==================================================================

    @staticmethod
    def _extract_numbering(
        text: str,
    ) -> NumberingInfo | None:
        """Extract hierarchical numbering."""

        match = OutlineReconstructor.NUMBERING_PATTERN.match(
            text
        )

        if not match:
            return None

        raw = match.group("number")

        try:
            components = tuple(
                int(value)
                for value in raw.split(".")
            )
        except ValueError:
            return None

        if not components:
            return None

        return NumberingInfo(
            raw=raw,
            level=len(components),
            components=components,
        )

    @staticmethod
    def _clean_title(
        text: str,
    ) -> str:
        """Remove numbering from a heading title."""

        match = OutlineReconstructor.NUMBERING_PATTERN.match(
            text
        )

        if match:
            title = match.group("title")
        else:
            title = text

        return " ".join(
            title.split()
        ).strip()

    # ==================================================================
    # Confidence
    # ==================================================================

    @staticmethod
    def _calculate_confidence(
        candidates: list[HeadingCandidate],
    ) -> float:
        """Calculate overall outline confidence."""

        if not candidates:
            return 0.0

        average_score = sum(
            candidate.score
            for candidate in candidates
        ) / len(candidates)

        numbered_count = sum(
            1
            for candidate in candidates
            if OutlineReconstructor._extract_numbering(
                candidate.element.text
            )
            is not None
        )

        numbering_ratio = (
            numbered_count
            / len(candidates)
        )

        confidence = (
            average_score * 0.70
            + numbering_ratio * 0.30
        )

        return round(
            min(1.0, confidence),
            3,
        )