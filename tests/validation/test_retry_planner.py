"""Tests for retry-planner's model-failover cycling.

The SWITCH_MODEL lever must advance through the ordered candidate
list one at a time and never re-pick a model that already failed,
so consecutive attempts are always "something different" and the
loop terminates even when every configured model is broken.
"""
from app.services.retrieval.schemas import RetrievalMethod, RetrievalScope
from app.services.validation.retry_planner import (
    AnswerRecoveryActionType,
    AnswerRetryPlanner,
    AnswerRetryPlannerConfig,
    _next_model,
)
from app.services.validation.schemas import (
    AnswerValidationIssue,
    AnswerValidationIssueCode,
    AnswerValidationResult,
    AnswerValidationSeverity,
)


def test_advances_to_next_candidate():
    candidates = ["a", "b", "c"]

    assert _next_model(candidates, "a") == "b"
    assert _next_model(candidates, "b") == "c"


def test_exhausts_without_repeating():
    candidates = ["a", "b"]

    assert _next_model(candidates, "a") == "b"
    assert _next_model(candidates, "b") is None


def test_unknown_current_starts_from_first_candidate():
    candidates = ["a", "b"]

    assert _next_model(candidates, "test-model") == "a"


def test_empty_candidates_never_switch():
    assert _next_model([], "a") is None


# =============================================================================
# Whole-document questions must never get funneled into one section
# =============================================================================


class StubRouter:
    def get_generation_candidates(self):
        return ["m1", "m2"]


def planner() -> AnswerRetryPlanner:
    return AnswerRetryPlanner(
        config=AnswerRetryPlannerConfig(max_attempts=3),
        router=StubRouter(),
    )


def result_with(*codes) -> AnswerValidationResult:
    return AnswerValidationResult(
        is_valid=False,
        score=0.32,
        issues=[
            AnswerValidationIssue(
                code=code,
                message=code.value,
                severity=AnswerValidationSeverity.ERROR,
            )
            for code in codes
        ],
    )


PATHS = [
    ("Jasser Cherif",),
    ("Jasser Cherif", "Education"),
    ("Jasser Cherif", "Experience"),
    ("Jasser Cherif", "Technical Skills"),
]


def test_broad_question_scoped_to_section_widens_back_to_root():
    scope = RetrievalScope(section_path_prefix=("Jasser Cherif", "Technical Skills"))

    decision = planner().plan(
        validation=result_with(
            AnswerValidationIssueCode.NO_EVIDENCE_RETRIEVED
        ),
        question="Summarize the whole document.",
        current_scope=scope,
        current_method=RetrievalMethod.HIERARCHICAL,
        current_model="m1",
        available_section_paths=PATHS,
        attempt_number=1,
    )

    assert decision.action == AnswerRecoveryActionType.WIDEN_SECTION
    assert decision.next_scope.section_path_prefix == ()


def test_broad_question_at_root_expands_pool_never_narrows():
    """Even when an Education child exists and the question says
    'education', a broad question must stay at the root scope."""
    scope = RetrievalScope(top_k=6)

    decision = planner().plan(
        validation=result_with(
            AnswerValidationIssueCode.NO_EVIDENCE_RETRIEVED
        ),
        question="What about his education and his experience?",
        current_scope=scope,
        current_method=RetrievalMethod.HIERARCHICAL,
        current_model="m1",
        available_section_paths=PATHS,
        attempt_number=1,
    )

    assert decision.action != AnswerRecoveryActionType.NARROW_SECTION
    assert decision.next_scope.section_path_prefix == ()
    assert decision.next_scope.top_k > 6


def test_specific_question_still_narrows_on_title_overlap():
    scope = RetrievalScope(top_k=6)

    decision = planner().plan(
        validation=result_with(
            AnswerValidationIssueCode.NO_EVIDENCE_RETRIEVED
        ),
        question="What is the hiring timeline of Team Alpha?",
        current_scope=scope,
        current_method=RetrievalMethod.HIERARCHICAL,
        current_model="m1",
        available_section_paths=[
            ("Team Alpha",),
            ("Team Omega",),
        ],
        attempt_number=1,
    )

    assert decision.action == AnswerRecoveryActionType.NARROW_SECTION
    assert decision.next_scope.section_path_prefix == ("Team Alpha",)


def test_coverage_defect_switches_model_without_retrying_retrieval():
    scope = RetrievalScope(top_k=6)

    decision = planner().plan(
        validation=result_with(
            AnswerValidationIssueCode.WHOLE_DOCUMENT_COVERAGE_MISMATCH
        ),
        question="What is this document about? Summarize it.",
        current_scope=scope,
        current_method=RetrievalMethod.HIERARCHICAL,
        current_model="m1",
        available_section_paths=PATHS,
        attempt_number=1,
    )

    assert decision.action == AnswerRecoveryActionType.SWITCH_MODEL
    assert decision.next_model == "m2"