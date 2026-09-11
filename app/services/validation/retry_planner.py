"""Retry planning for the answer-validation loop.

Answers this question exactly: *given a failed answer validation,
what, concretely, should change before the next attempt?*

Mirrors `app.services.ingestion.recovery.RecoveryPlanner`: pure,
side-effect-free, and enforces the same invariant -- a retry that
does not change anything (retrieval scope, retrieval strategy, or
model) is a repetition, not a recovery. If nothing plausible is left
to change, this planner gives up rather than looping forever or
silently repeating.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from app.providers.llm.router import LLMRouter, llm_router
from app.services.generation.prompt_rules import (
    is_whole_document_question,
)
from app.services.retrieval.schemas import RetrievalMethod, RetrievalScope
from app.services.retrieval.scope_navigation import (
    best_child_by_keyword_overlap,
    children_of,
    parent_of,
)
from app.services.validation.schemas import (
    AnswerValidationIssueCode,
    AnswerValidationResult,
)


def _next_model(
    candidates: list[str], current_model: str
) -> str | None:
    """The next candidate after `current_model` in the ordered list.

    Strictly advances (never re-picks an already-used model) and
    returns None once the list is exhausted, so the SWITCH_MODEL
    lever always changes the model AND the loop always terminates.
    """
    if not candidates:
        return None

    try:
        index = candidates.index(current_model)
    except ValueError:
        # Current model is not in the candidate list (custom test
        # model): start from the first configured candidate.
        index = -1

    next_index = index + 1

    if next_index >= len(candidates):
        return None

    return candidates[next_index]

# Issues that point at bad/insufficient *retrieval* -- the fix is a
# different search (narrower, broader, or a different strategy
# entirely), not a different model.
_RETRIEVAL_QUALITY_CODES = frozenset(
    {
        AnswerValidationIssueCode.NO_EVIDENCE_RETRIEVED,
        AnswerValidationIssueCode.UNCITED_FACTUAL_ANSWER,
        AnswerValidationIssueCode.QUOTE_NOT_FOUND_IN_SOURCE,
    }
)

# Issues that point at a *generation* defect (the model ignored the
# contract) rather than bad retrieval -- the fix is a different model.
_GENERATION_DEFECT_CODES = frozenset(
    {
        AnswerValidationIssueCode.EMPTY_ANSWER,
        AnswerValidationIssueCode.UNSUPPORTED_CITATION_INDEX,
        # A whole-document answer that cites only one of several
        # sections is a breadth defect of the generator, not a search
        # problem: the evidence already contained every section.
        AnswerValidationIssueCode.WHOLE_DOCUMENT_COVERAGE_MISMATCH,
    }
)


class AnswerRecoveryActionType(StrEnum):
    ACCEPT = "accept"
    NARROW_SECTION = "narrow_section"
    WIDEN_SECTION = "widen_section"
    SWITCH_TO_HYBRID = "switch_to_hybrid"
    SWITCH_MODEL = "switch_model"
    GIVE_UP = "give_up"


@dataclass(slots=True, frozen=True)
class AnswerRecoveryDecision:
    action: AnswerRecoveryActionType
    reason: str
    next_scope: RetrievalScope | None = None
    next_model: str | None = None


@dataclass(slots=True, frozen=True)
class AnswerRetryPlannerConfig:
    max_attempts: int = 3
    max_top_k: int = 20
    top_k_step: int = 4


class AnswerRetryPlanner:

    def __init__(
        self,
        config: AnswerRetryPlannerConfig | None = None,
        router: LLMRouter | None = None,
    ) -> None:
        self.config = config or AnswerRetryPlannerConfig()
        self.router = router or llm_router

    def plan(
        self,
        *,
        validation: AnswerValidationResult,
        question: str,
        current_scope: RetrievalScope,
        current_method: RetrievalMethod,
        current_model: str,
        available_section_paths: list[tuple[str, ...]],
        attempt_number: int,
    ) -> AnswerRecoveryDecision:
        if validation.is_valid:
            return AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.ACCEPT,
                reason=(
                    "Answer validation passed "
                    f"(score={validation.score:.2f})."
                ),
            )

        if attempt_number >= self.config.max_attempts:
            return AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.GIVE_UP,
                reason=(
                    "Answer validation still failing after "
                    f"{attempt_number} attempt(s); maximum of "
                    f"{self.config.max_attempts} reached."
                ),
            )

        codes = validation.issue_codes()
        next_model = _next_model(
            self.router.get_generation_candidates(), current_model
        )
        broad = (
            current_method == RetrievalMethod.HIERARCHICAL
            and is_whole_document_question(question)
        )
        prefix = current_scope.section_path_prefix

        # ----------------------------------------------------------------
        # Whole-document questions must never be answered from, or get
        # stuck in, a single section. Before any other lever, pull the
        # scope back to the document root so the evidence can cover
        # every section.
        # ----------------------------------------------------------------
        if (
            broad
            and prefix
            and () not in current_scope.tried_prefixes
        ):
            return AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.WIDEN_SECTION,
                reason=(
                    "The question spans the whole document but "
                    "retrieval is scoped to "
                    f"'{' > '.join(prefix)}'; widening to the "
                    "document root so every section is in evidence."
                ),
                next_scope=current_scope.moved_to(()),
            )

        # ----------------------------------------------------------------
        # Priority 1: pure generation defects (contract violations) --
        # a different retrieval would not fix a model ignoring the
        # citation format, so try a different model directly.
        # ----------------------------------------------------------------

        if codes & _GENERATION_DEFECT_CODES and not (
            codes & _RETRIEVAL_QUALITY_CODES
        ):
            if next_model is not None:
                return AnswerRecoveryDecision(
                    action=AnswerRecoveryActionType.SWITCH_MODEL,
                    reason=(
                        "The answer violated the output contract "
                        f"(model '{current_model}'); retrying "
                        f"generation with fallback model "
                        f"'{next_model}'."
                    ),
                    next_model=next_model,
                )

            return AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.GIVE_UP,
                reason=(
                    "Generation kept violating the output contract "
                    "and no fallback model is configured."
                ),
            )

        # ----------------------------------------------------------------
        # Priority 2: retrieval-quality issues -- escalate through
        # concrete, different searches before touching the model.
        # ----------------------------------------------------------------

        if codes & _RETRIEVAL_QUALITY_CODES:
            if current_method == RetrievalMethod.HIERARCHICAL:
                children = children_of(prefix, available_section_paths)

                untried_children = [
                    child
                    for child in children
                    if child not in current_scope.tried_prefixes
                ]

                if not broad:
                    best_child = best_child_by_keyword_overlap(
                        question, untried_children
                    )

                    if best_child is not None:
                        return AnswerRecoveryDecision(
                            action=(
                                AnswerRecoveryActionType
                                .NARROW_SECTION
                            ),
                            reason=(
                                "Evidence under "
                                f"'{' > '.join(prefix) or 'the document root'}' "
                                "did not ground the answer; descending "
                                "into the more specific section "
                                f"'{' > '.join(best_child)}'."
                            ),
                            next_scope=current_scope.moved_to(
                                best_child
                            ),
                        )

                parent = parent_of(prefix)

                if prefix and parent not in current_scope.tried_prefixes:
                    return AnswerRecoveryDecision(
                        action=(
                            AnswerRecoveryActionType.WIDEN_SECTION
                        ),
                        reason=(
                            "No untried subsection helped; widening "
                            "to the parent section "
                            f"'{' > '.join(parent) or 'the document root'}'."
                        ),
                        next_scope=current_scope.moved_to(parent),
                    )

                if current_scope.top_k < self.config.max_top_k:
                    return AnswerRecoveryDecision(
                        action=(
                            AnswerRecoveryActionType.WIDEN_SECTION
                        ),
                        reason=(
                            "Hierarchical evidence did not ground the "
                            "answer; expanding the candidate pool to "
                            f"{current_scope.top_k + self.config.top_k_step}."
                        ),
                        next_scope=current_scope.with_expanded_top_k(
                            self.config.top_k_step
                        ),
                    )

                return AnswerRecoveryDecision(
                    action=AnswerRecoveryActionType.SWITCH_TO_HYBRID,
                    reason=(
                        "Hierarchical navigation is exhausted at "
                        "this scope; switching to hybrid BM25 + "
                        "vector search over the whole document."
                    ),
                )

            # Already hybrid: broaden the candidate pool once before
            # giving up on retrieval-side fixes.
            if current_scope.top_k < self.config.max_top_k:
                return AnswerRecoveryDecision(
                    action=AnswerRecoveryActionType.WIDEN_SECTION,
                    reason=(
                        "Hybrid retrieval did not surface grounded "
                        "evidence; expanding the candidate pool to "
                        f"{current_scope.top_k + self.config.top_k_step}."
                    ),
                    next_scope=current_scope.with_expanded_top_k(
                        self.config.top_k_step
                    ),
                )

        # ----------------------------------------------------------------
        # Priority 3: retrieval-side options exhausted -- switch to the
        # next generation model as the last concrete lever.
        # ----------------------------------------------------------------

        if next_model is not None:
            return AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.SWITCH_MODEL,
                reason=(
                    "Retrieval-side options are exhausted; "
                    "retrying generation with fallback model "
                    f"'{next_model}'."
                ),
                next_model=next_model,
            )

        return AnswerRecoveryDecision(
            action=AnswerRecoveryActionType.GIVE_UP,
            reason=(
                "No further corrective action is available for the "
                "remaining validation issues."
            ),
        )
