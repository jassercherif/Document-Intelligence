"""Validation for reconstructed document outlines.

The validator is intentionally deterministic and side-effect free.

It does not modify a DocumentOutline.

Its responsibility is to:

    1. Inspect the reconstructed hierarchy.
    2. Detect structural inconsistencies.
    3. Produce machine-readable validation issues.
    4. Calculate an overall validation score.
    5. Decide whether the outline is acceptable.

The orchestration layer is responsible for deciding what to do when
validation fails.

Example:

    outline
       ↓
    OutlineValidator
       ↓
    invalid + issues
       ↓
    Recovery strategy

A retry must change something. The validator therefore exposes enough
diagnostic information for a future workflow to select a different
strategy or reconstruction configuration.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from app.services.ingestion.schemas import (
    DocumentOutline,
    OutlineNode,
    OutlineValidationResult,
    ValidationIssue,
    ValidationIssueCode,
    ValidationSeverity,
)


@dataclass(slots=True, frozen=True)
class OutlineValidatorConfig:
    """Configuration for outline validation."""

    # A document can technically contain one heading, but such an outline
    # usually provides insufficient structure for our ingestion pipeline.
    min_headings: int = 2

    # Level 1 is the top-level hierarchy.
    min_level: int = 1

    # Prevent pathological or accidentally inferred deep structures.
    max_level: int = 10

    # A child should normally not jump from level 1 directly to level 4.
    max_level_jump: int = 1

    # Confidence values below this threshold generate a warning.
    min_confidence: float = 0.50

    # The final score required for the outline to be considered valid.
    min_validation_score: float = 0.70

    # Scoring penalties.
    warning_penalty: float = 0.05
    error_penalty: float = 0.20


@dataclass(slots=True)
class _NodeContext:
    """Internal flattened representation used by validation."""

    node: OutlineNode
    traversal_index: int
    parent: OutlineNode | None


class OutlineValidator:
    """Validate the structural quality of a DocumentOutline."""

    def __init__(
        self,
        config: OutlineValidatorConfig | None = None,
    ) -> None:
        self.config = config or OutlineValidatorConfig()

    def validate(
        self,
        outline: DocumentOutline,
    ) -> OutlineValidationResult:
        """Validate an outline and return diagnostics."""

        issues: list[ValidationIssue] = []

        contexts = self._flatten_outline(
            outline.nodes
        )

        checked_nodes = len(contexts)

        if not contexts:
            issues.append(
                ValidationIssue(
                    code=ValidationIssueCode.EMPTY_OUTLINE,
                    message=(
                        "The reconstructed outline contains no nodes."
                    ),
                    severity=ValidationSeverity.ERROR,
                )
            )

            return self._build_result(
                issues=issues,
                checked_nodes=0,
                max_depth=0,
                duplicate_count=0,
            )

        max_depth = max(
            context.node.level
            for context in contexts
        )

        # ------------------------------------------------------------
        # 1. Minimum structure
        # ------------------------------------------------------------

        self._validate_heading_count(
            contexts=contexts,
            issues=issues,
        )

        # ------------------------------------------------------------
        # 2. Node-level validation
        # ------------------------------------------------------------

        self._validate_node_properties(
            contexts=contexts,
            issues=issues,
        )

        # ------------------------------------------------------------
        # 3. Hierarchy validation
        # ------------------------------------------------------------

        self._validate_hierarchy(
            contexts=contexts,
            issues=issues,
        )

        # ------------------------------------------------------------
        # 4. Page ordering
        # ------------------------------------------------------------

        self._validate_page_order(
            contexts=contexts,
            issues=issues,
        )

        # ------------------------------------------------------------
        # 5. Duplicate headings
        # ------------------------------------------------------------

        duplicate_count = self._validate_duplicates(
            contexts=contexts,
            issues=issues,
        )

        # ------------------------------------------------------------
        # 6. Numbering consistency
        # ------------------------------------------------------------

        self._validate_numbering(
            contexts=contexts,
            issues=issues,
        )

        # ------------------------------------------------------------
        # 7. Overall outline confidence
        # ------------------------------------------------------------

        self._validate_outline_confidence(
            outline=outline,
            issues=issues,
        )

        return self._build_result(
            issues=issues,
            checked_nodes=checked_nodes,
            max_depth=max_depth,
            duplicate_count=duplicate_count,
        )

    # ==================================================================
    # Flattening
    # ==================================================================

    def _flatten_outline(
        self,
        nodes: list[OutlineNode],
    ) -> list[_NodeContext]:
        """Flatten the hierarchy in document reading order."""

        contexts: list[_NodeContext] = []

        def visit(
            current_nodes: list[OutlineNode],
            parent: OutlineNode | None,
        ) -> None:
            for node in current_nodes:
                contexts.append(
                    _NodeContext(
                        node=node,
                        traversal_index=len(contexts),
                        parent=parent,
                    )
                )

                visit(
                    current_nodes=node.children,
                    parent=node,
                )

        visit(
            current_nodes=nodes,
            parent=None,
        )

        return contexts

    # ==================================================================
    # Basic validation
    # ==================================================================

    def _validate_heading_count(
        self,
        contexts: list[_NodeContext],
        issues: list[ValidationIssue],
    ) -> None:
        """Check that enough headings were reconstructed."""

        if len(contexts) < self.config.min_headings:
            issues.append(
                ValidationIssue(
                    code=ValidationIssueCode.TOO_FEW_HEADINGS,
                    message=(
                        "The outline contains "
                        f"{len(contexts)} heading(s), but at least "
                        f"{self.config.min_headings} are expected."
                    ),
                    # Sparse outlines are not a stylistic nit: they are one of the
                    # two conditions RecoveryPlanner knows how to fix by lowering
                    # the heading-candidate threshold and retrying. If this stays a
                    # WARNING, the score/error-count check below lets is_valid=True
                    # fire on attempt 1 with as little as a single heading, so the
                    # recovery loop never gets a chance to look for the ones a
                    # higher threshold missed. ERROR forces at least one more
                    # attempt at a lower threshold before anything this thin can
                    # be accepted.
                    severity=ValidationSeverity.ERROR,
                )
            )

    def _validate_node_properties(
        self,
        contexts: list[_NodeContext],
        issues: list[ValidationIssue],
    ) -> None:
        """Validate individual node properties."""

        for context in contexts:
            node = context.node

            if not self._is_valid_level(node.level):
                issues.append(
                    ValidationIssue(
                        code=ValidationIssueCode.INVALID_LEVEL,
                        message=(
                            f"Heading '{node.title}' has invalid "
                            f"level {node.level}. Expected a value "
                            f"between {self.config.min_level} and "
                            f"{self.config.max_level}."
                        ),
                        severity=ValidationSeverity.ERROR,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

            if node.level > self.config.max_level:
                issues.append(
                    ValidationIssue(
                        code=ValidationIssueCode.EXCESSIVE_DEPTH,
                        message=(
                            f"Heading '{node.title}' exceeds the "
                            f"maximum allowed hierarchy depth of "
                            f"{self.config.max_level}."
                        ),
                        severity=ValidationSeverity.ERROR,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

            if node.page_number < 1:
                issues.append(
                    ValidationIssue(
                        code=ValidationIssueCode.INVALID_PAGE_NUMBER,
                        message=(
                            f"Heading '{node.title}' has invalid page "
                            f"number {node.page_number}."
                        ),
                        severity=ValidationSeverity.ERROR,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

            if not 0.0 <= node.confidence <= 1.0:
                issues.append(
                    ValidationIssue(
                        code=ValidationIssueCode.INVALID_CONFIDENCE,
                        message=(
                            f"Heading '{node.title}' has invalid "
                            f"confidence {node.confidence}. "
                            "Expected a value between 0.0 and 1.0."
                        ),
                        severity=ValidationSeverity.ERROR,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

            elif node.confidence < self.config.min_confidence:
                issues.append(
                    ValidationIssue(
                        code=ValidationIssueCode.LOW_CONFIDENCE,
                        message=(
                            f"Heading '{node.title}' has low confidence "
                            f"({node.confidence:.2f})."
                        ),
                        severity=ValidationSeverity.WARNING,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

    # ==================================================================
    # Hierarchy
    # ==================================================================

    def _validate_hierarchy(
        self,
        contexts: list[_NodeContext],
        issues: list[ValidationIssue],
    ) -> None:
        """Validate parent/child level relationships."""

        for context in contexts:
            node = context.node
            parent = context.parent

            # Root nodes must be level 1.
            if parent is None:
                if node.level != self.config.min_level:
                    issues.append(
                        ValidationIssue(
                            code=ValidationIssueCode.INVALID_LEVEL,
                            message=(
                                f"Root heading '{node.title}' has "
                                f"level {node.level}. Root headings "
                                "must have level 1."
                            ),
                            severity=ValidationSeverity.ERROR,
                            page_number=node.page_number,
                            node_title=node.title,
                            level=node.level,
                        )
                    )

                continue

            expected_level = parent.level + 1

            if node.level != expected_level:
                difference = node.level - parent.level

                if difference > self.config.max_level_jump:
                    code = ValidationIssueCode.LEVEL_JUMP
                    message = (
                        f"Heading '{node.title}' jumps from parent "
                        f"level {parent.level} to level {node.level}. "
                        f"Expected level {expected_level}."
                    )
                else:
                    code = ValidationIssueCode.INVALID_LEVEL
                    message = (
                        f"Heading '{node.title}' has level "
                        f"{node.level}, but its parent "
                        f"'{parent.title}' has level {parent.level}. "
                        f"A child is expected to have level "
                        f"{expected_level}."
                    )

                issues.append(
                    ValidationIssue(
                        code=code,
                        message=message,
                        severity=ValidationSeverity.ERROR,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

    # ==================================================================
    # Page order
    # ==================================================================

    def _validate_page_order(
        self,
        contexts: list[_NodeContext],
        issues: list[ValidationIssue],
    ) -> None:
        """Ensure headings do not move backwards through the document."""

        previous_page: int | None = None

        for context in contexts:
            node = context.node

            if (
                previous_page is not None
                and node.page_number < previous_page
            ):
                issues.append(
                    ValidationIssue(
                        code=ValidationIssueCode.PAGE_ORDER_VIOLATION,
                        message=(
                            f"Heading '{node.title}' appears on page "
                            f"{node.page_number}, after a heading on "
                            f"page {previous_page}."
                        ),
                        severity=ValidationSeverity.ERROR,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

            previous_page = node.page_number

    # ==================================================================
    # Duplicates
    # ==================================================================

    def _validate_duplicates(
        self,
        contexts: list[_NodeContext],
        issues: list[ValidationIssue],
    ) -> int:
        """Detect suspicious duplicate headings.

        The same heading may legitimately occur more than once in a
        document, so duplicates are warnings rather than errors.
        """

        by_title: dict[str, list[OutlineNode]] = defaultdict(list)

        for context in contexts:
            normalized_title = self._normalize_title(
                context.node.title
            )

            if normalized_title:
                by_title[normalized_title].append(
                    context.node
                )

        duplicate_count = 0

        for nodes in by_title.values():
            if len(nodes) <= 1:
                continue

            duplicate_count += len(nodes) - 1

            first_node = nodes[0]

            issues.append(
                ValidationIssue(
                    code=ValidationIssueCode.DUPLICATE_HEADING,
                    message=(
                        f"Heading '{first_node.title}' appears "
                        f"{len(nodes)} times in the outline."
                    ),
                    severity=ValidationSeverity.WARNING,
                    page_number=first_node.page_number,
                    node_title=first_node.title,
                    level=first_node.level,
                )
            )

        return duplicate_count

    @staticmethod
    def _normalize_title(
        title: str,
    ) -> str:
        """Normalize a title for duplicate detection."""

        return " ".join(
            title.casefold().split()
        )

    # ==================================================================
    # Numbering
    # ==================================================================

    def _validate_numbering(
        self,
        contexts: list[_NodeContext],
        issues: list[ValidationIssue],
    ) -> None:
        """Validate that numbering depth matches hierarchy depth.

        Examples:

            1        → level 1
            1.2      → level 2
            1.2.3    → level 3

        We intentionally validate only numbering depth here.

        Full sequential validation, such as checking whether 1.1 is
        followed by 1.2 rather than 1.7, can be added later because
        real-world documents often contain intentionally omitted
        sections.
        """

        for context in contexts:
            node = context.node

            if not node.numbering:
                continue

            parts = node.numbering.split(".")

            if not all(
                part.isdigit()
                for part in parts
            ):
                issues.append(
                    ValidationIssue(
                        code=(
                            ValidationIssueCode
                            .NUMBERING_INCONSISTENCY
                        ),
                        message=(
                            f"Heading '{node.title}' contains invalid "
                            f"numbering '{node.numbering}'."
                        ),
                        severity=ValidationSeverity.WARNING,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )
                continue

            numbering_level = len(parts)

            if numbering_level != node.level:
                issues.append(
                    ValidationIssue(
                        code=(
                            ValidationIssueCode
                            .NUMBERING_INCONSISTENCY
                        ),
                        message=(
                            f"Heading '{node.title}' has numbering "
                            f"'{node.numbering}', which implies level "
                            f"{numbering_level}, but the reconstructed "
                            f"level is {node.level}."
                        ),
                        severity=ValidationSeverity.WARNING,
                        page_number=node.page_number,
                        node_title=node.title,
                        level=node.level,
                    )
                )

    # ==================================================================
    # Outline confidence
    # ==================================================================

    def _validate_outline_confidence(
        self,
        outline: DocumentOutline,
        issues: list[ValidationIssue],
    ) -> None:
        """Validate the confidence of the entire reconstruction."""

        if not 0.0 <= outline.confidence <= 1.0:
            issues.append(
                ValidationIssue(
                    code=ValidationIssueCode.INVALID_CONFIDENCE,
                    message=(
                        f"The outline has invalid confidence "
                        f"{outline.confidence}. Expected a value "
                        "between 0.0 and 1.0."
                    ),
                    severity=ValidationSeverity.ERROR,
                )
            )

        elif outline.confidence < self.config.min_confidence:
            issues.append(
                ValidationIssue(
                    code=ValidationIssueCode.LOW_CONFIDENCE,
                    message=(
                        "The overall outline confidence is low "
                        f"({outline.confidence:.2f})."
                    ),
                    severity=ValidationSeverity.WARNING,
                )
            )

    # ==================================================================
    # Result construction
    # ==================================================================

    def _build_result(
        self,
        *,
        issues: list[ValidationIssue],
        checked_nodes: int,
        max_depth: int,
        duplicate_count: int,
    ) -> OutlineValidationResult:
        """Calculate the final validation result."""

        error_count = sum(
            1
            for issue in issues
            if issue.severity == ValidationSeverity.ERROR
        )

        warning_count = sum(
            1
            for issue in issues
            if issue.severity == ValidationSeverity.WARNING
        )

        score = (
            1.0
            - (
                error_count
                * self.config.error_penalty
            )
            - (
                warning_count
                * self.config.warning_penalty
            )
        )

        score = max(
            0.0,
            min(1.0, score),
        )

        is_valid = (
            error_count == 0
            and score >= self.config.min_validation_score
        )

        return OutlineValidationResult(
            is_valid=is_valid,
            score=round(score, 3),
            issues=issues,
            checked_nodes=checked_nodes,
            max_depth=max_depth,
            duplicate_count=duplicate_count,
            error_count=error_count,
            warning_count=warning_count,
        )

    # ==================================================================
    # Helpers
    # ==================================================================

    def _is_valid_level(
        self,
        level: int,
    ) -> bool:
        """Return whether a hierarchy level is within bounds."""

        return (
            self.config.min_level
            <= level
            <= self.config.max_level
        )