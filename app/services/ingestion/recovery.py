"""Recovery planning for the outline reconstruction/validation loop.

This module answers exactly one question: *given a failed validation,
what, concretely, should change before the next attempt?*

It is deliberately pure and side-effect free:
    - no PDF parsing
    - no typography analysis
    - no outline reconstruction
    - no I/O of any kind

It only inspects an `OutlineValidationResult` and the
`ReconstructionParameters` that produced it, and returns a
`RecoveryDecision`. This keeps the policy testable with plain
dataclasses and keeps `IngestionPipeline` (the orchestrator) free of
branching logic.

Design invariant enforced here:

    A retry that does not change the reconstruction parameters is a
    repetition, not a recovery. `RecoveryPlanner` never proposes a
    RETRY-style action whose `next_parameters` equals the parameters
    of the attempt just evaluated; if no change would help, it
    proposes FALLBACK instead.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.services.ingestion.schemas import (
    OutlineValidationResult,
    ReconstructionParameters,
    RecoveryActionType,
    RecoveryDecision,
    ValidationIssueCode,
)

# Issue codes that can plausibly be fixed by lowering the heading
# candidate threshold (i.e. the outline is too *sparse*).
_SPARSE_OUTLINE_CODES = frozenset(
    {
        ValidationIssueCode.EMPTY_OUTLINE,
        ValidationIssueCode.TOO_FEW_HEADINGS,
    }
)

# Issue codes that can plausibly be fixed by capping hierarchy depth
# (i.e. the outline is structurally too *deep* or too *jagged*).
_EXCESSIVE_DEPTH_CODES = frozenset(
    {
        ValidationIssueCode.EXCESSIVE_DEPTH,
        ValidationIssueCode.LEVEL_JUMP,
    }
)

# Issue codes that are informational/cosmetic and neither block
# acceptance on their own nor justify a retry.
_NON_BLOCKING_CODES = frozenset(
    {
        ValidationIssueCode.DUPLICATE_HEADING,
        ValidationIssueCode.NUMBERING_INCONSISTENCY,
        ValidationIssueCode.PAGE_ORDER_VIOLATION,
        ValidationIssueCode.LOW_CONFIDENCE,
    }
)


@dataclass(slots=True, frozen=True)
class RecoveryPlannerConfig:
    """Tunable bounds for the recovery policy."""

    max_attempts: int = 3

    heading_threshold_step: float = 0.10

    depth_cap_step: int = 1


class RecoveryPlanner:
    """Decide the next corrective action after a failed validation."""

    def __init__(
        self,
        config: RecoveryPlannerConfig | None = None,
    ) -> None:
        self.config = config or RecoveryPlannerConfig()

    def plan(
        self,
        validation: OutlineValidationResult,
        current_parameters: ReconstructionParameters,
        attempt_number: int,
    ) -> RecoveryDecision:
        """Decide what should happen after `validation`.

        Args:
            validation:
                Result of validating the outline produced with
                `current_parameters`.

            current_parameters:
                The parameters that produced the evaluated outline.

            attempt_number:
                1-indexed number of the attempt just evaluated.

        Returns:
            A `RecoveryDecision` describing ACCEPT, a RETRY with
            concretely different parameters, or FALLBACK.
        """

        if validation.is_valid:
            return RecoveryDecision(
                action=RecoveryActionType.ACCEPT,
                reason=(
                    "Outline validation passed "
                    f"(score={validation.score:.2f})."
                ),
            )

        if attempt_number >= self.config.max_attempts:
            return RecoveryDecision(
                action=RecoveryActionType.FALLBACK,
                reason=(
                    f"Validation still failing after "
                    f"{attempt_number} attempt(s); "
                    f"maximum of {self.config.max_attempts} reached."
                ),
                addressed_issue_codes=sorted(
                    validation.issue_codes(),
                    key=lambda code: code.value,
                ),
            )

        issue_codes = validation.issue_codes()

        depth_issues = issue_codes & _EXCESSIVE_DEPTH_CODES
        sparse_issues = issue_codes & _SPARSE_OUTLINE_CODES
        only_non_blocking = issue_codes and issue_codes.issubset(
            _NON_BLOCKING_CODES
        )

        # ----------------------------------------------------------------
        # Priority 1: structural depth problems.
        #
        # A jagged/over-deep outline is corrected by capping depth,
        # regardless of whether sparse-outline signals are *also*
        # present -- fixing depth first avoids masking level-jump
        # errors behind a threshold change that wouldn't touch them.
        # ----------------------------------------------------------------

        if depth_issues:
            proposed_max_level = max(
                current_parameters.max_level
                - self.config.depth_cap_step,
                2,
            )

            next_parameters = (
                current_parameters.with_capped_depth(
                    proposed_max_level
                )
            )

            if next_parameters != current_parameters:
                return RecoveryDecision(
                    action=(
                        RecoveryActionType
                        .COLLAPSE_EXCESSIVE_DEPTH
                    ),
                    reason=(
                        "Outline is structurally too deep or "
                        "jagged; capping max hierarchy level to "
                        f"{next_parameters.max_level}."
                    ),
                    addressed_issue_codes=sorted(
                        depth_issues,
                        key=lambda code: code.value,
                    ),
                    next_parameters=next_parameters,
                )

        # ----------------------------------------------------------------
        # Priority 2: outline too sparse.
        # ----------------------------------------------------------------

        if sparse_issues:
            next_parameters = (
                current_parameters.with_lower_threshold(
                    step=self.config.heading_threshold_step,
                    floor=0.30,
                )
            )

            if next_parameters != current_parameters:
                return RecoveryDecision(
                    action=(
                        RecoveryActionType
                        .LOWER_HEADING_THRESHOLD
                    ),
                    reason=(
                        "Too few headings were reconstructed; "
                        "lowering the heading candidate threshold "
                        "to "
                        f"{next_parameters.heading_candidate_threshold}."
                    ),
                    addressed_issue_codes=sorted(
                        sparse_issues,
                        key=lambda code: code.value,
                    ),
                    next_parameters=next_parameters,
                )

        # ----------------------------------------------------------------
        # Priority 3: only non-blocking issues remain.
        #
        # These (duplicates, numbering drift, page-order noise, low
        # confidence) are not addressed by any parameter this planner
        # controls. If they are also the *only* issues and there were
        # no validation errors, accept with the warnings recorded
        # rather than retrying pointlessly.
        # ----------------------------------------------------------------

        if only_non_blocking and validation.error_count == 0:
            return RecoveryDecision(
                action=RecoveryActionType.ACCEPT,
                reason=(
                    "Only non-blocking issues remain "
                    f"(score={validation.score:.2f}); accepting "
                    "with warnings rather than retrying without a "
                    "corrective change."
                ),
                addressed_issue_codes=sorted(
                    issue_codes,
                    key=lambda code: code.value,
                ),
            )

        # ----------------------------------------------------------------
        # Nothing left that this planner knows how to fix.
        # ----------------------------------------------------------------

        return RecoveryDecision(
            action=RecoveryActionType.FALLBACK,
            reason=(
                "No parameter change available would plausibly "
                "resolve the remaining validation issues."
            ),
            addressed_issue_codes=sorted(
                issue_codes,
                key=lambda code: code.value,
            ),
        )
