"""Domain schemas for the document ingestion pipeline.

These models represent internal application contracts between ingestion
components.

They deliberately do not depend on:
    - FastAPI
    - SQLAlchemy
    - Docling
    - PyMuPDF

External libraries should be adapted at the boundary of the application.

Pipeline:

    PDF
      ↓
    PDFParser ──► existing OutlineNodes (embedded TOC / bookmarks)
      ↓
    ParsedDocument
      ↓
    TypographyAnalyzer
      ↓
    TypographyAnalysis
      ↓
    OutlineReconstructor
      ↓
    DocumentOutline
      ↓
    OutlineValidator
      ↓
    OutlineValidationResult
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


# ============================================================================
# Parsed document
# ============================================================================


class TextElementType(StrEnum):
    """Classification of an extracted document element."""

    UNKNOWN = "unknown"
    TEXT = "text"
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    LIST = "list"
    TABLE = "table"


@dataclass(slots=True)
class TextElement:
    """A textual element extracted from a document.

    The parser records observable properties only. Semantic interpretation,
    such as deciding whether the element is a heading, belongs to later
    pipeline stages.
    """

    text: str
    page_number: int

    # Typography
    font_name: str | None = None
    font_size: float | None = None
    bold: bool = False
    italic: bool = False

    # Geometry
    x: float | None = None
    y: float | None = None
    width: float | None = None
    height: float | None = None

    # Parser-specific metadata
    color: int | None = None
    flags: int | None = None

    # Initial classification
    element_type: TextElementType = TextElementType.UNKNOWN


@dataclass(slots=True)
class ParsedPage:
    """Parsed representation of one document page."""

    page_number: int
    elements: list[TextElement] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class DocumentTextStats:
    """Deterministic text-extraction quality metrics for one document."""

    page_count: int
    non_empty_page_count: int
    empty_page_count: int
    character_count: int
    word_count: int

    @property
    def non_empty_page_ratio(self) -> float:
        if self.page_count <= 0:
            return 0.0
        return self.non_empty_page_count / self.page_count


@dataclass(slots=True)
class ParsedDocument:
    """Application-level representation of a parsed document."""

    pages: list[ParsedPage] = field(default_factory=list)

    page_count: int = 0

    has_text: bool = False
    has_typography: bool = False

    text_stats: DocumentTextStats = field(
        default_factory=lambda: DocumentTextStats(
            page_count=0,
            non_empty_page_count=0,
            empty_page_count=0,
            character_count=0,
            word_count=0,
        )
    )

    # Outline nodes recovered from an embedded table of contents
    # (PDF bookmarks). Empty when the PDF ships no usable outline;
    # the pipeline then falls back to typography reconstruction.
    existing_outline_nodes: list["OutlineNode"] = field(
        default_factory=list
    )

    parser_name: str = "unknown"

    @property
    def has_existing_outline(self) -> bool:
        """True when the document embeds a table of contents."""

        return bool(self.existing_outline_nodes)


# ============================================================================
# Typography analysis
# ============================================================================


@dataclass(slots=True, frozen=True)
class TypographyStyle:
    """A normalized typography style."""

    font_name: str | None
    font_size: float
    bold: bool
    italic: bool


class TypographyStrength(StrEnum):
    """Strength of the detected typographical hierarchy."""

    NONE = "none"
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"


@dataclass(slots=True)
class TypographyProfile:
    """Statistical typography profile for a document."""

    total_elements: int = 0
    elements_with_font_size: int = 0

    unique_font_sizes: list[float] = field(default_factory=list)
    unique_font_names: list[str] = field(default_factory=list)

    styles: list[TypographyStyle] = field(default_factory=list)

    font_size_frequencies: dict[float, int] = field(default_factory=dict)

    style_frequencies: dict[TypographyStyle, int] = field(
        default_factory=dict
    )

    min_font_size: float | None = None
    max_font_size: float | None = None
    median_font_size: float | None = None


@dataclass(slots=True)
class HeadingCandidate:
    """A possible heading identified during typography analysis.

    A candidate is a hypothesis, not a confirmed outline node.
    """

    element: TextElement
    score: float
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TypographyAnalysis:
    """Result of document typography analysis."""

    has_typographical_hierarchy: bool

    strength: TypographyStrength

    confidence: float

    profile: TypographyProfile

    heading_candidates: list[HeadingCandidate] = field(
        default_factory=list
    )

    reasons: list[str] = field(default_factory=list)


# ============================================================================
# Document outline
# ============================================================================


class OutlineSource(StrEnum):
    """Source from which an outline was obtained."""

    EXISTING = "existing"
    TYPOGRAPHY = "typography"
    FALLBACK = "fallback"


@dataclass(slots=True)
class OutlineNode:
    """A node in the logical document hierarchy.

    Example:

        1. Introduction
            level = 1

        1.1 Background
            level = 2
    """

    title: str

    level: int

    page_number: int

    confidence: float

    source: OutlineSource

    numbering: str | None = None

    # Vertical position of the source TextElement this node was
    # reconstructed from, set by the typography reconstructor.
    # Lets downstream stages (chunking) locate the heading inside
    # the element stream. None for nodes coming from an embedded
    # TOC; those fall back to text/page-based anchoring.
    anchor_y: float | None = None

    children: list["OutlineNode"] = field(default_factory=list)


@dataclass(slots=True)
class DocumentOutline:
    """A reconstructed logical document outline."""

    nodes: list[OutlineNode] = field(default_factory=list)

    source: OutlineSource = OutlineSource.TYPOGRAPHY

    confidence: float = 0.0

    # This field is updated by the validation stage.
    is_valid: bool = False


# ============================================================================
# Outline validation
# ============================================================================


class ValidationIssueCode(StrEnum):
    """Machine-readable codes describing outline validation issues."""

    EMPTY_OUTLINE = "empty_outline"

    TOO_FEW_HEADINGS = "too_few_headings"

    INVALID_LEVEL = "invalid_level"

    LEVEL_JUMP = "level_jump"

    EXCESSIVE_DEPTH = "excessive_depth"

    INVALID_PAGE_NUMBER = "invalid_page_number"

    PAGE_ORDER_VIOLATION = "page_order_violation"

    DUPLICATE_HEADING = "duplicate_heading"

    INVALID_CONFIDENCE = "invalid_confidence"

    LOW_CONFIDENCE = "low_confidence"

    NUMBERING_INCONSISTENCY = "numbering_inconsistency"


class ValidationSeverity(StrEnum):
    """Severity assigned to a validation issue."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(slots=True)
class ValidationIssue:
    """One issue discovered during outline validation."""

    code: ValidationIssueCode

    message: str

    severity: ValidationSeverity

    page_number: int | None = None

    node_title: str | None = None

    level: int | None = None


@dataclass(slots=True)
class OutlineValidationResult:
    """Result produced by OutlineValidator.

    `issues` provides machine-readable diagnostics that can later be used
    by the recovery/orchestration layer to decide what should change before
    another reconstruction attempt.
    """

    is_valid: bool

    score: float

    issues: list[ValidationIssue] = field(default_factory=list)

    checked_nodes: int = 0

    max_depth: int = 0

    duplicate_count: int = 0

    error_count: int = 0

    warning_count: int = 0

    def has_issue(
        self,
        code: ValidationIssueCode,
    ) -> bool:
        """Return True when an issue with the given code exists."""

        return any(
            issue.code == code
            for issue in self.issues
        )

    def issue_codes(self) -> frozenset[ValidationIssueCode]:
        """Return the distinct set of issue codes present."""

        return frozenset(
            issue.code
            for issue in self.issues
        )


# ============================================================================
# Reconstruction parameters
# ============================================================================


@dataclass(slots=True, frozen=True)
class ReconstructionParameters:
    """Tunable knobs shared by the typography → reconstruction stages.

    A single object travels through the recovery loop so that every
    retry attempt is fully reproducible from its parameters alone,
    and so that two attempts can be compared for equality to guarantee
    that a retry always changes *something*.
    """

    heading_candidate_threshold: float
    max_level: int

    def with_lower_threshold(
        self,
        step: float,
        floor: float,
    ) -> "ReconstructionParameters":
        """Return a copy with a more permissive heading threshold."""

        new_threshold = max(
            floor,
            round(self.heading_candidate_threshold - step, 3),
        )

        return ReconstructionParameters(
            heading_candidate_threshold=new_threshold,
            max_level=self.max_level,
        )

    def with_capped_depth(
        self,
        new_max_level: int,
    ) -> "ReconstructionParameters":
        """Return a copy with a shallower maximum hierarchy depth."""

        return ReconstructionParameters(
            heading_candidate_threshold=(
                self.heading_candidate_threshold
            ),
            max_level=min(self.max_level, new_max_level),
        )


# ============================================================================
# Recovery
# ============================================================================


class RecoveryActionType(StrEnum):
    """The kind of corrective action chosen between retry attempts.

    Each action must correspond to a concrete, observable change to
    `ReconstructionParameters` (or to an explicit acceptance/fallback
    decision). A recovery action that would leave parameters unchanged
    is never proposed — see `RecoveryPlanner`.
    """

    ACCEPT = "accept"

    LOWER_HEADING_THRESHOLD = "lower_heading_threshold"

    COLLAPSE_EXCESSIVE_DEPTH = "collapse_excessive_depth"

    FALLBACK = "fallback"


@dataclass(slots=True)
class RecoveryDecision:
    """Outcome of one recovery-planning step.

    `next_parameters` is populated only for actions that trigger
    another reconstruction attempt. It is guaranteed by
    `RecoveryPlanner` to differ from the parameters that produced the
    outline currently being evaluated.
    """

    action: RecoveryActionType

    reason: str

    addressed_issue_codes: list[ValidationIssueCode] = field(
        default_factory=list
    )

    next_parameters: ReconstructionParameters | None = None


@dataclass(slots=True)
class IngestionAttempt:
    """One reconstruction/validation attempt, kept for observability."""

    attempt_number: int

    parameters: ReconstructionParameters

    outline: DocumentOutline

    validation: OutlineValidationResult

    decision: RecoveryDecision


@dataclass(slots=True)
class IngestionOutlineResult:
    """Final outcome of the outline-recovery loop.

    `succeeded` is True only when an outline was explicitly accepted
    by the recovery planner (`RecoveryActionType.ACCEPT`) or when the
    document's embedded table of contents passed validation. When
    False, `outline.source` is `OutlineSource.FALLBACK`: the caller
    should not rely on hierarchical navigation for this document and
    should route retrieval to the unstructured (BM25 + vector)
    strategy instead.

    `existing_outline_validation` is populated only when the accepted
    outline came from the embedded TOC branch; it records why the
    document's own hierarchy was trusted.
    """

    outline: DocumentOutline

    validation: OutlineValidationResult

    succeeded: bool

    attempts: list[IngestionAttempt] = field(
        default_factory=list
    )

    existing_outline_validation: OutlineValidationResult | None = (
        None
    )

    @property
    def attempt_count(self) -> int:
        return len(self.attempts)