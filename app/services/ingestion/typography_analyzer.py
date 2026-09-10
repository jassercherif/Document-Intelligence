"""Typography analysis for document structure recovery.

The purpose of this module is to determine whether a PDF contains
enough typographical evidence to reconstruct a document hierarchy.

It does NOT build the final outline.

It produces:
    - a typography profile
    - heading candidates
    - confidence
    - explainable reasons

The next stage will consume these candidates to reconstruct
the actual hierarchy.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from statistics import median
from typing import Iterable

from app.services.ingestion.schemas import (
    HeadingCandidate,
    ParsedDocument,
    TextElement,
    TypographyAnalysis,
    TypographyProfile,
    TypographyStrength,
    TypographyStyle,
)
from app.services.ingestion.text_filters import (
    is_toc_leader_line,
)


class TypographyAnalyzer:
    """Analyze typographical hierarchy in a parsed document."""

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    MIN_TEXT_LENGTH = 2
    MAX_HEADING_LENGTH = 180

    # A heading normally shouldn't consume a huge amount of text.
    MAX_HEADING_WORDS = 25

    # A style must occur at least this many times to be considered
    # a stable document style, unless it is a particularly strong
    # heading candidate.
    MIN_STYLE_OCCURRENCES = 2

    # Minimum font-size ratio relative to body font size.
    LARGE_FONT_RATIO = 1.15
    VERY_LARGE_FONT_RATIO = 1.35

    # Score thresholds.
    HEADING_CANDIDATE_THRESHOLD = 0.55
    STRONG_HIERARCHY_THRESHOLD = 0.70
    MODERATE_HIERARCHY_THRESHOLD = 0.50
    WEAK_HIERARCHY_THRESHOLD = 0.30

    # A retry must not be allowed to lower the bar into noise.
    MIN_HEADING_CANDIDATE_THRESHOLD = 0.30

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        heading_candidate_threshold: float = (
            HEADING_CANDIDATE_THRESHOLD
        ),
    ) -> None:
        """Create a typography analyzer.

        Args:
            heading_candidate_threshold:
                Minimum score for a text element to be considered a
                heading candidate. Exposed as a constructor parameter
                (rather than only a class constant) so the ingestion
                recovery loop can retry with a more permissive value
                when too few headings were detected.
        """

        if not (
            self.MIN_HEADING_CANDIDATE_THRESHOLD
            <= heading_candidate_threshold
            <= 1.0
        ):
            raise ValueError(
                "heading_candidate_threshold must be between "
                f"{self.MIN_HEADING_CANDIDATE_THRESHOLD} and 1.0, "
                f"got {heading_candidate_threshold}."
            )

        self.heading_candidate_threshold = (
            heading_candidate_threshold
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        document: ParsedDocument,
    ) -> TypographyAnalysis:
        """Analyze typography across the entire document.

        Args:
            document:
                Parsed PDF representation.

        Returns:
            TypographyAnalysis containing:
                - typography profile
                - heading candidates
                - confidence
                - explainable reasons
        """

        elements = list(
            self._iter_text_elements(document)
        )

        profile = self._build_profile(elements)

        if not elements:
            return TypographyAnalysis(
                has_typographical_hierarchy=False,
                strength=TypographyStrength.NONE,
                confidence=0.0,
                profile=profile,
                reasons=[
                    "No textual elements were extracted."
                ],
            )

        if not profile.styles:
            return TypographyAnalysis(
                has_typographical_hierarchy=False,
                strength=TypographyStrength.NONE,
                confidence=0.0,
                profile=profile,
                reasons=[
                    "No usable typography metadata was extracted."
                ],
            )

        body_font_size = (
            self._estimate_body_font_size(
                elements
            )
        )

        candidates = self._find_heading_candidates(
            elements=elements,
            profile=profile,
            body_font_size=body_font_size,
        )

        strength, confidence, reasons = (
            self._evaluate_hierarchy(
                elements=elements,
                profile=profile,
                candidates=candidates,
                body_font_size=body_font_size,
            )
        )

        return TypographyAnalysis(
            has_typographical_hierarchy=(
                strength != TypographyStrength.NONE
            ),
            strength=strength,
            confidence=confidence,
            profile=profile,
            heading_candidates=candidates,
            reasons=reasons,
        )

    # ==================================================================
    # Element extraction
    # ==================================================================

    @staticmethod
    def _iter_text_elements(
        document: ParsedDocument,
    ) -> Iterable[TextElement]:
        """Yield all meaningful text elements."""

        for page in document.pages:
            for element in page.elements:
                text = element.text.strip()

                if not text:
                    continue

                if len(text) < TypographyAnalyzer.MIN_TEXT_LENGTH:
                    continue

                yield element

    # ==================================================================
    # Profile
    # ==================================================================

    def _build_profile(
        self,
        elements: list[TextElement],
    ) -> TypographyProfile:
        """Build statistical typography profile."""

        font_sizes: list[float] = []
        font_names: set[str] = set()

        styles_counter: Counter[
            TypographyStyle
        ] = Counter()

        for element in elements:

            if element.font_size is None:
                continue

            font_size = self._normalize_font_size(
                element.font_size
            )

            font_sizes.append(font_size)

            if element.font_name:
                font_names.add(
                    element.font_name
                )

            style = TypographyStyle(
                font_name=element.font_name,
                font_size=font_size,
                bold=element.bold,
                italic=element.italic,
            )

            styles_counter[style] += 1

        unique_sizes = sorted(
            set(font_sizes)
        )

        styles = list(
            styles_counter.keys()
        )

        return TypographyProfile(
            total_elements=len(elements),
            elements_with_font_size=len(
                font_sizes
            ),
            unique_font_sizes=unique_sizes,
            unique_font_names=sorted(
                font_names
            ),
            styles=styles,
            font_size_frequencies=dict(
                Counter(font_sizes)
            ),
            style_frequencies=dict(
                styles_counter
            ),
            min_font_size=(
                min(font_sizes)
                if font_sizes
                else None
            ),
            max_font_size=(
                max(font_sizes)
                if font_sizes
                else None
            ),
            median_font_size=(
                median(font_sizes)
                if font_sizes
                else None
            ),
        )

    @staticmethod
    def _normalize_font_size(
        value: float,
    ) -> float:
        """Normalize tiny floating-point differences.

        PDFs often contain values such as:

            11.999999
            12.000001
            12.0

        These should represent the same logical font size.
        """

        return round(value, 1)

    # ==================================================================
    # Body font estimation
    # ==================================================================

    def _estimate_body_font_size(
        self,
        elements: list[TextElement],
    ) -> float | None:
        """Estimate the dominant body font size.

        We use weighted frequency rather than simply taking the
        smallest or median font size.

        Body text is normally one of the most frequent styles.
        """

        sizes: list[float] = []

        for element in elements:
            if element.font_size is None:
                continue

            text = element.text.strip()

            # Avoid allowing enormous blocks to dominate.
            weight = min(
                max(len(text) // 40, 1),
                5,
            )

            normalized_size = (
                self._normalize_font_size(
                    element.font_size
                )
            )

            sizes.extend(
                [normalized_size] * weight
            )

        if not sizes:
            return None

        counts = Counter(sizes)

        return counts.most_common(1)[0][0]

    # ==================================================================
    # Heading candidates
    # ==================================================================

    def _find_heading_candidates(
        self,
        elements: list[TextElement],
        profile: TypographyProfile,
        body_font_size: float | None,
    ) -> list[HeadingCandidate]:
        """Identify probable heading candidates."""

        candidates: list[HeadingCandidate] = []

        for element in elements:

            if element.font_size is None:
                continue

            text = self._normalize_text(
                element.text
            )

            if not text:
                continue

            if len(text) > self.MAX_HEADING_LENGTH:
                continue

            if len(text.split()) > self.MAX_HEADING_WORDS:
                continue

            # Table-of-contents leader lines (". . . . .") and TOC
            # entries visually tied to them are never headings; they
            # merely repeat real titles from an earlier page.
            if is_toc_leader_line(element.text):
                continue

            score = 0.0
            reasons: list[str] = []

            # ----------------------------------------------------------
            # Signal 1: font size
            # ----------------------------------------------------------

            size_score = self._font_size_score(
                element.font_size,
                body_font_size,
            )

            if size_score > 0:
                score += 0.35 * size_score

                if size_score >= 0.8:
                    reasons.append(
                        "font size is substantially "
                        "larger than body text"
                    )
                elif size_score >= 0.4:
                    reasons.append(
                        "font size is larger "
                        "than body text"
                    )

            # ----------------------------------------------------------
            # Signal 2: bold
            # ----------------------------------------------------------

            if element.bold:
                score += 0.20

                reasons.append(
                    "bold typography"
                )

            # ----------------------------------------------------------
            # Signal 3: style rarity
            # ----------------------------------------------------------

            rarity_score = (
                self._style_rarity_score(
                    element,
                    profile,
                )
            )

            score += 0.15 * rarity_score

            if rarity_score >= 0.7:
                reasons.append(
                    "typography style is relatively rare"
                )

            # ----------------------------------------------------------
            # Signal 4: text shape
            # ----------------------------------------------------------

            shape_score = (
                self._text_shape_score(text)
            )

            score += 0.15 * shape_score

            if shape_score >= 0.7:
                reasons.append(
                    "text shape is consistent "
                    "with a heading"
                )

            # ----------------------------------------------------------
            # Signal 5: numbering
            # ----------------------------------------------------------

            if self._looks_numbered(text):
                score += 0.15

                reasons.append(
                    "text uses heading-like numbering"
                )

            # ----------------------------------------------------------
            # Signal 6: punctuation
            # ----------------------------------------------------------

            if self._looks_like_sentence(text):
                score -= 0.10

            # ----------------------------------------------------------
            # Signal 7: all-caps short label
            #
            # Numbering and font-size separation are the strongest
            # signals, but many real documents -- resumes/CVs above
            # all -- mark sections only by casing (EXPERIENCE,
            # EDUCATION, SKILLS) with little or no size/weight
            # difference from body text. Without this signal such a
            # document has zero typographic hierarchy and falls
            # straight through to flat chunking even though a human
            # reader clearly sees sections. This signal alone is
            # deliberately not enough to cross the default threshold;
            # it works together with the recovery loop's threshold
            # lowering (`RecoveryPlanner`) for documents where caps
            # is the *only* usable cue.
            # ----------------------------------------------------------

            if self._looks_all_caps_label(text):
                score += 0.20

                reasons.append(
                    "text is a short all-caps label"
                )

            score = max(
                0.0,
                min(1.0, score),
            )

            if (
                score
                >= self.heading_candidate_threshold
            ):
                candidates.append(
                    HeadingCandidate(
                        element=element,
                        score=round(score, 3),
                        reasons=reasons,
                    )
                )

        candidates.sort(
            key=lambda candidate: (
                candidate.element.page_number,
                candidate.element.y
                if candidate.element.y is not None
                else math.inf,
            )
        )

        return candidates

    # ==================================================================
    # Heading signals
    # ==================================================================

    def _font_size_score(
        self,
        font_size: float,
        body_font_size: float | None,
    ) -> float:
        """Score relative font size."""

        if body_font_size is None:
            return 0.0

        ratio = (
            font_size / body_font_size
        )

        if ratio >= self.VERY_LARGE_FONT_RATIO:
            return 1.0

        if ratio >= self.LARGE_FONT_RATIO:
            return 0.65

        if ratio > 1.0:
            return 0.30

        return 0.0

    def _style_rarity_score(
        self,
        element: TextElement,
        profile: TypographyProfile,
    ) -> float:
        """Score how unusual an element's style is."""

        if element.font_size is None:
            return 0.0

        style = TypographyStyle(
            font_name=element.font_name,
            font_size=self._normalize_font_size(
                element.font_size
            ),
            bold=element.bold,
            italic=element.italic,
        )

        frequency = (
            profile.style_frequencies.get(
                style,
                0,
            )
        )

        if frequency == 0:
            return 1.0

        if frequency == 1:
            return 1.0

        if frequency <= 3:
            return 0.75

        if frequency <= 10:
            return 0.40

        return 0.0

    @staticmethod
    def _text_shape_score(
        text: str,
    ) -> float:
        """Estimate whether text has a heading-like shape."""

        words = text.split()

        if not words:
            return 0.0

        score = 0.0

        # Short text is more likely to be a heading.
        if len(words) <= 3:
            score += 0.50
        elif len(words) <= 7:
            score += 0.30
        elif len(words) <= 12:
            score += 0.10

        # Heading text is often not a complete sentence.
        if not text.endswith(
            (".", "?", "!", ";")
        ):
            score += 0.30

        # Very long lines are unlikely to be headings.
        if len(text) <= 80:
            score += 0.20

        return min(1.0, score)

    @staticmethod
    def _looks_numbered(
        text: str,
    ) -> bool:
        """Detect common section numbering patterns."""

        patterns = (
            r"^\d+\.\s+",
            r"^\d+\.\d+\s+",
            r"^\d+\.\d+\.\d+\s+",
            r"^[IVXLCDM]+\.\s+",
            r"^[A-Z]\.\s+",
            r"^\([a-zA-Z0-9]+\)\s+",
        )

        return any(
            re.match(pattern, text)
            for pattern in patterns
        )

    @staticmethod
    def _looks_all_caps_label(
        text: str,
    ) -> bool:
        """Detect short, all-caps section-like labels.

        Targets patterns like "EXPERIENCE", "WORK EXPERIENCE", or
        "EDUCATION & TRAINING": every letter uppercase, short enough
        to be a label rather than a shouted sentence, and not a bare
        acronym/initialism (which is usually 1-2 letters and already
        handled, or scored, elsewhere).
        """

        letters = [
            character
            for character in text
            if character.isalpha()
        ]

        # Deliberately conservative: many CVs list short tech
        # acronyms (MCP, JWT, RAG, OCR...) as standalone bolded/
        # capitalised tokens inside a skills section. Those are
        # exactly as "all caps and short" as a real header like
        # SKILLS, so length is the only cheap signal available to
        # tell them apart without page geometry. 5 letters clears
        # every 2-4 letter acronym while still matching genuine
        # short headers (SKILLS, ABOUT, SUMMARY...). It will not
        # catch a 5-letter acronym that happens to also be a real
        # word (e.g. a project name) -- that residual false
        # positive is accepted rather than guessed away.
        if len(letters) < 5:
            return False

        if not all(
            character.isupper()
            for character in letters
        ):
            return False

        words = text.split()

        if not (1 <= len(words) <= 5):
            return False

        return True

    @staticmethod
    def _looks_like_sentence(
        text: str,
    ) -> bool:
        """Detect sentence-like text."""

        words = text.split()

        if len(words) < 5:
            return False

        return text.endswith(
            (".", "?", "!")
        )

    @staticmethod
    def _normalize_text(
        text: str,
    ) -> str:
        """Normalize whitespace."""

        return " ".join(
            text.split()
        )

    # ==================================================================
    # Overall hierarchy evaluation
    # ==================================================================

    def _evaluate_hierarchy(
        self,
        elements: list[TextElement],
        profile: TypographyProfile,
        candidates: list[HeadingCandidate],
        body_font_size: float | None,
    ) -> tuple[
        TypographyStrength,
        float,
        list[str],
    ]:
        """Determine whether typography provides usable hierarchy."""

        reasons: list[str] = []

        if body_font_size is None:
            return (
                TypographyStrength.NONE,
                0.0,
                [
                    "Unable to estimate body font size."
                ],
            )

        if not candidates:
            return (
                TypographyStrength.NONE,
                0.0,
                [
                    "No sufficiently strong heading "
                    "candidates were found."
                ],
            )

        # --------------------------------------------------------------
        # Signal 1: proportion of candidate headings
        # --------------------------------------------------------------

        candidate_ratio = (
            len(candidates)
            / max(len(elements), 1)
        )

        # If nearly everything is considered a heading,
        # the classifier is probably too permissive.
        if candidate_ratio > 0.25:
            reasons.append(
                "Too many text elements look like headings; "
                "typographical hierarchy may be unreliable."
            )

            candidate_quality = 0.2

        elif candidate_ratio > 0.10:
            candidate_quality = 0.6

            reasons.append(
                "A meaningful minority of text elements "
                "appear to be headings."
            )

        else:
            candidate_quality = 1.0

            reasons.append(
                "Heading candidates are relatively sparse "
                "compared with body text."
            )

        # --------------------------------------------------------------
        # Signal 2: number of distinct font sizes
        # --------------------------------------------------------------

        distinct_sizes = len(
            profile.unique_font_sizes
        )

        if distinct_sizes >= 3:
            hierarchy_levels_score = 1.0

            reasons.append(
                "The document contains multiple font-size levels."
            )

        elif distinct_sizes == 2:
            hierarchy_levels_score = 0.55

            reasons.append(
                "The document contains two distinct font-size levels."
            )

        else:
            hierarchy_levels_score = 0.0

            reasons.append(
                "The document does not contain enough "
                "font-size variation."
            )

        # --------------------------------------------------------------
        # Signal 3: size separation
        # --------------------------------------------------------------

        larger_sizes = [
            size
            for size in profile.unique_font_sizes
            if size > body_font_size
        ]

        if larger_sizes:
            separation_score = min(
                1.0,
                (
                    max(larger_sizes)
                    / body_font_size
                    - 1.0
                )
                / 0.50,
            )

            separation_score = max(
                0.0,
                separation_score,
            )

            reasons.append(
                "At least one typography level is larger "
                "than the estimated body font."
            )

        else:
            separation_score = 0.0

        # --------------------------------------------------------------
        # Signal 4: bold distinction
        # --------------------------------------------------------------

        bold_count = sum(
            1
            for element in elements
            if element.bold
        )

        bold_ratio = (
            bold_count
            / max(len(elements), 1)
        )

        if 0.01 <= bold_ratio <= 0.30:
            bold_score = 1.0

            reasons.append(
                "Bold typography is used selectively."
            )

        elif bold_ratio > 0:
            bold_score = 0.4

        else:
            bold_score = 0.0

        # --------------------------------------------------------------
        # Final score
        # --------------------------------------------------------------

        confidence = (
            candidate_quality * 0.35
            + hierarchy_levels_score * 0.25
            + separation_score * 0.20
            + bold_score * 0.20
        )

        confidence = max(
            0.0,
            min(1.0, confidence),
        )

        if (
            confidence
            >= self.STRONG_HIERARCHY_THRESHOLD
        ):
            strength = TypographyStrength.STRONG

        elif (
            confidence
            >= self.MODERATE_HIERARCHY_THRESHOLD
        ):
            strength = TypographyStrength.MODERATE

        elif (
            confidence
            >= self.WEAK_HIERARCHY_THRESHOLD
        ):
            strength = TypographyStrength.WEAK

        else:
            strength = TypographyStrength.NONE

        return (
            strength,
            round(confidence, 3),
            reasons,
        )