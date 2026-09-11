"""Tests for the LangGraph QA workflow and its retry routing.

Covers the graph's decision routing (accept / narrow-and-retry /
switch-to-hybrid / give-up) with the REAL `AnswerValidator` and
`AnswerRetryPlanner` where possible, and scripted fakes where the
point under test is graph routing rather than planner policy.
"""
import os

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_DB", "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("SECRET_KEY", "test-secret")

from uuid import uuid4

import pytest

from app.providers.llm.router import LLMRouter, LLMTask
from app.services.generation.schemas import AnswerContract, Citation
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalMethod,
    RetrievalResult,
    RetrievedChunk,
)
from app.services.validation.answer_validator import AnswerValidator
from app.services.validation.retry_planner import (
    AnswerRecoveryActionType,
    AnswerRecoveryDecision,
    AnswerRetryPlanner,
)
from app.workflows.document_qa_workflow import DocumentQAWorkflow
from app.workflows.schemas import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    QAOutcome,
)

GROUNDED_TEXT = "Alpha body text describing the hiring process."


def make_chunk(path: tuple[str, ...], text: str) -> IndexedChunk:
    return IndexedChunk(
        id=str(uuid4()),
        text=text,
        section_path=path,
        heading_title=path[-1] if path else None,
        page_start=1,
        page_end=1,
        embedding=None,
    )


def hit(chunk: IndexedChunk, method: RetrievalMethod) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, score=0.9, method=method)


def grounded_answer() -> AnswerContract:
    return AnswerContract(
        answer="Alpha body text describing the hiring process [1].",
        citations=[Citation(source_id=1, quote="Alpha body text.")],
        confidence="high",
        insufficient_evidence=False,
    )


class FakeRouter(LLMRouter):
    def __init__(
        self,
        model: str = "gen-model",
        fallback: str | None = None,
    ):
        self._model = model
        self._fallback = fallback
        self.settings = None

    def get_model(self, task: LLMTask) -> str:
        return self._model

    def get_fallback_model(self, task: LLMTask) -> str | None:
        return self._fallback

    def get_generation_candidates(self) -> list[str]:
        return [self._model, *([self._fallback] if self._fallback else [])]


class SequenceRetrievalService:
    """Returns a scripted list of evidence per `retrieve` call."""

    def __init__(self, results):
        self._results = list(results)
        self.calls = 0

    async def retrieve(self, **kwargs):
        index = min(self.calls, len(self._results) - 1)
        self.calls += 1
        chunks = self._results[index]
        method = (
            RetrievalMethod.HIERARCHICAL
            if kwargs["has_hierarchy"]
            else RetrievalMethod.HYBRID
        )
        return RetrievalResult(
            chunks=list(chunks),
            method=method,
            scope=kwargs["scope"],
        )


class SequenceGenerationService:
    def __init__(self, answers):
        self._answers = list(answers)
        self.calls = 0

    async def generate(self, question, evidence, model, history=None):
        index = min(self.calls, len(self._answers) - 1)
        self.calls += 1
        return self._answers[index], None


class ScriptedPlanner:
    """Returns a queue of `AnswerRecoveryDecision`s (last one repeats)."""

    def __init__(self, decisions):
        self._decisions = list(decisions)
        self.calls = 0

    def plan(self, **kwargs):
        index = min(self.calls, len(self._decisions) - 1)
        self.calls += 1
        return self._decisions[index]


def workflow(
    retrieval,
    generation,
    planner,
    *,
    fallback_model: str | None = None,
) -> DocumentQAWorkflow:
    return DocumentQAWorkflow(
        retrieval_service=retrieval,
        generation_service=generation,
        answer_validator=AnswerValidator(),
        retry_planner=planner,
        router=FakeRouter(fallback=fallback_model),
    )


# =============================================================================
# Accept on the first attempt
# =============================================================================


@pytest.mark.asyncio
async def test_first_attempt_accepts_grounded_answer():
    chunks = [make_chunk(("Alpha",), GROUNDED_TEXT)]

    retrieval = SequenceRetrievalService(
        [[hit(chunks[0], RetrievalMethod.HIERARCHICAL)]]
    )
    generation = SequenceGenerationService([grounded_answer()])
    planner = AnswerRetryPlanner(router=FakeRouter(fallback=None))

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="What is in Alpha?",
        top_k=6,
    )

    assert isinstance(outcome, QAOutcome)
    assert outcome.succeeded is True
    assert len(outcome.attempts) == 1
    assert outcome.answer.answer == grounded_answer().answer


# =============================================================================
# Failed validation narrows the scope to a child section, then accepts
# =============================================================================


@pytest.mark.asyncio
async def test_retry_descends_into_child_section_then_accepts():
    """A SPECIFIC question (no whole-document words) narrows into the
    section whose title overlaps it, then accepts a grounded answer.

    Note the question deliberately avoids whole-document words
    ("about"/"summarize"/...) -- those must stay at the root scope."""
    unrelated = make_chunk(("Team Omega",), "Lots of unrelated body text here.")
    answer_chunk = make_chunk(("Team Alpha",), GROUNDED_TEXT)
    chunks = [unrelated, answer_chunk]

    retrieval = SequenceRetrievalService(
        [
            [],  # attempt 1: no evidence -> NO_EVIDENCE_RETRIEVED (error)
            [hit(answer_chunk, RetrievalMethod.HIERARCHICAL)],
        ]
    )
    generation = SequenceGenerationService(
        [
            AnswerContract(
                answer="guess",
                citations=[Citation(source_id=1, quote="nothing")],
                insufficient_evidence=False,
            ),
            grounded_answer(),
        ]
    )
    planner = AnswerRetryPlanner(router=FakeRouter(fallback=None))

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="What is the hiring timeline of Team Alpha?",
        top_k=6,
    )

    assert outcome.succeeded is True
    assert len(outcome.attempts) == 2

    # Attempt 1 started at the document root (no evidence retrieved).
    assert outcome.attempts[0].scope.section_path_prefix == ()
    assert outcome.attempts[0].decision_action == (
        AnswerRecoveryActionType.NARROW_SECTION.value
    )

    # The planner descended into the section whose title best overlaps
    # the question before re-retrieving.
    assert outcome.attempts[1].scope.section_path_prefix == (
        "Team Alpha",
    )
    assert outcome.attempts[1].decision_action == (
        AnswerRecoveryActionType.ACCEPT.value
    )


# =============================================================================
# Exhausted evidence never yields a confident wrong answer
# =============================================================================


@pytest.mark.asyncio
async def test_exhausted_attempts_return_honest_insufficient_evidence():
    chunks = [
        make_chunk(("Chapter1",), "Unrelated content one."),
        make_chunk(("Chapter2",), "Unrelated content two."),
    ]

    retrieval = SequenceRetrievalService([[] for _ in range(5)])
    generation = SequenceGenerationService(
        [
            AnswerContract(
                answer="a confident guess",
                citations=[],
                insufficient_evidence=False,
            )
        ]
    )
    planner = AnswerRetryPlanner(router=FakeRouter(fallback=None))

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="Where is the treasure?",
        top_k=6,
    )

    assert outcome.succeeded is False
    assert outcome.answer.insufficient_evidence is True
    assert outcome.answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert outcome.answer.citations == []
    assert len(outcome.attempts) == 3  # QA_MAX_ATTEMPTS, then give up


# =============================================================================
# Hierarchical navigation exhausted -> switch to hybrid BM25 + vector
# =============================================================================


@pytest.mark.asyncio
async def test_switch_to_hybrid_after_hierarchical_navigation_exhausted():
    chunks = [make_chunk(("Solo",), GROUNDED_TEXT)]

    retrieval = SequenceRetrievalService(
        [
            [hit(chunks[0], RetrievalMethod.HIERARCHICAL)],
            [hit(chunks[0], RetrievalMethod.HYBRID)],
        ]
    )
    generation = SequenceGenerationService([grounded_answer(), grounded_answer()])
    planner = ScriptedPlanner(
        [
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.SWITCH_TO_HYBRID,
                reason="No subsection to descend into.",
            ),
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.ACCEPT,
                reason="Validated.",
            ),
        ]
    )

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="Tell me about Solo.",
        top_k=6,
    )

    assert outcome.succeeded is True
    assert len(outcome.attempts) == 2
    assert outcome.attempts[0].method == RetrievalMethod.HIERARCHICAL
    assert outcome.attempts[1].method == RetrievalMethod.HYBRID

    # Switching to hybrid must mark the abandoned scope as tried to
    # keep the no-repetition invariant on the retrieval side.
    assert () in outcome.attempts[1].scope.tried_prefixes


# =============================================================================
# Give-up is a first-class route (forced honest answer)
# =============================================================================


@pytest.mark.asyncio
async def test_give_up_forces_honest_answer_even_when_model_confident():
    chunks = [make_chunk(("Alpha",), GROUNDED_TEXT)]

    retrieval = SequenceRetrievalService(
        [[hit(chunks[0], RetrievalMethod.HIERARCHICAL)]]
    )
    generation = SequenceGenerationService(
        [
            AnswerContract(
                answer="The treasure is here.",
                citations=[],
                confidence="high",
                insufficient_evidence=False,
            )
        ]
    )
    planner = ScriptedPlanner(
        [
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.GIVE_UP,
                reason="Nothing further to correct.",
            )
        ]
    )

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=False,
        question="Where is the treasure?",
        top_k=6,
    )

    assert outcome.succeeded is False
    assert outcome.answer.insufficient_evidence is True
    assert outcome.answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert outcome.answer.citations == []
    assert outcome.answer.confidence == "low"


@pytest.mark.asyncio
async def test_give_up_replaces_empty_placeholder_with_honest_message():
    """Even when the model flagged insufficient evidence, an EMPTY
    refusal is a failure placeholder -- give_up must surface the
    honest message, not an empty string."""
    chunks = [make_chunk(("Alpha",), GROUNDED_TEXT)]

    retrieval = SequenceRetrievalService(
        [[hit(chunks[0], RetrievalMethod.HIERARCHICAL)]]
    )
    generation = SequenceGenerationService(
        [
            AnswerContract(
                answer="",  # transport/parse failure placeholder
                citations=[],
                confidence="low",
                insufficient_evidence=True,
            )
        ]
    )
    planner = ScriptedPlanner(
        [
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.GIVE_UP,
                reason="All recovery levers exhausted.",
            )
        ]
    )

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=False,
        question="Where is the treasure?",
        top_k=6,
    )

    assert outcome.succeeded is False
    assert outcome.answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert outcome.answer.insufficient_evidence is True


# =============================================================================
# Model switch on a pure generation contract violation
# =============================================================================


@pytest.mark.asyncio
async def test_generation_defect_switches_model_before_retrying():
    chunks = [make_chunk(("Alpha",), GROUNDED_TEXT)]

    grounded = [hit(chunks[0], RetrievalMethod.HIERARCHICAL)]
    retrieval = SequenceRetrievalService([grounded, grounded])
    generation = SequenceGenerationService([grounded_answer(), grounded_answer()])
    planner = ScriptedPlanner(
        [
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.SWITCH_MODEL,
                reason="Contract violated; retrying with fallback.",
                next_model="fallback-model",
            ),
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.ACCEPT,
                reason="Validated.",
            ),
        ]
    )

    wf = workflow(retrieval, generation, planner, fallback_model="fallback-model")
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="What is in Alpha?",
        top_k=6,
    )

    assert outcome.succeeded is True
    assert len(outcome.attempts) == 2
    assert outcome.attempts[0].model == "gen-model"
    assert outcome.attempts[1].model == "fallback-model"


# =============================================================================
# Generation failure placeholder is NOT accepted: it must retry, then succeed
# =============================================================================


@pytest.mark.asyncio
async def test_generation_failure_placeholder_triggers_model_switch():
    """An empty-insufficient placeholder (LLM transport/parse failure)
    must be treated as invalid and rerouted -- here via SWITCH_MODEL
    -- instead of terminating the question as a 1-attempt success."""
    chunks = [make_chunk(("Alpha",), GROUNDED_TEXT)]

    grounded = [hit(chunks[0], RetrievalMethod.HIERARCHICAL)]
    retrieval = SequenceRetrievalService([grounded, grounded])
    generation = SequenceGenerationService(
        [
            AnswerContract(
                answer="",  # failure placeholder shape
                citations=[],
                confidence="low",
                insufficient_evidence=True,
            ),
            grounded_answer(),
        ]
    )
    planner = ScriptedPlanner(
        [
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.SWITCH_MODEL,
                reason=(
                    "Empty answer flagged as insufficient: "
                    "generation failure, retrying with fallback."
                ),
                next_model="fallback-model",
            ),
            AnswerRecoveryDecision(
                action=AnswerRecoveryActionType.ACCEPT,
                reason="Validated.",
            ),
        ]
    )

    wf = workflow(retrieval, generation, planner, fallback_model="fallback-model")
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="What is in Alpha?",
        top_k=6,
    )

    assert outcome.succeeded is True
    assert len(outcome.attempts) == 2
    assert outcome.attempts[0].validation.is_valid is False
    assert outcome.attempts[1].answer == grounded_answer()


@pytest.mark.asyncio
async def test_forced_refusal_without_evidence_retries_instead_of_accepting():
    """No-evidence + refusal is a forced response: validator marks it
    invalid, so the planner must change retrieval (narrow) rather than
    terminate after a single attempt."""
    unrelated = make_chunk(("Team Omega",), "Unrelated body text.")
    answer_chunk = make_chunk(("Team Alpha",), GROUNDED_TEXT)
    chunks = [unrelated, answer_chunk]

    retrieval = SequenceRetrievalService(
        [
            [],  # attempt 1: empty evidence -> forced refusal below
            [hit(answer_chunk, RetrievalMethod.HIERARCHICAL)],
        ]
    )
    generation = SequenceGenerationService(
        [
            AnswerContract(
                answer="No sources cover this.",
                citations=[],
                confidence="low",
                insufficient_evidence=True,
            ),
            grounded_answer(),
        ]
    )
    planner = AnswerRetryPlanner(router=FakeRouter(fallback=None))

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="Explain the Alpha hiring timeline.",
        top_k=6,
    )

    assert outcome.succeeded is True
    assert len(outcome.attempts) == 2
    assert outcome.attempts[1].scope.section_path_prefix == (
        "Team Alpha",
    )


# =============================================================================
# Whole-document questions: never answered from a single section
# =============================================================================


@pytest.mark.asyncio
async def test_summarize_document_stays_at_root_and_switches_model_when_partial():
    """Regression for the real bug: "What is this document about?"
    on a multi-section CV answered ONLY from the Technical Skills
    section because (1) retrieval narrowed alphabetically and (2) a
    skills-only answer passed validation.

    Now: root evidence spans every section, a single-section answer
    fails the whole-document coverage check, the planner switches
    model instead of narrowing, and the full answer is accepted at
    the root scope."""
    skills = make_chunk(
        ("Technical Skills",), "TECHNICAL SKILLS: Python, FastAPI."
    )
    education = make_chunk(
        ("Education",), "EDUCATION: Master in Computer Science."
    )
    experience = make_chunk(
        ("Experience",), "EXPERIENCE: AI Software Engineer."
    )
    talos = make_chunk(
        ("Talos",), "TALOS: multi-agent AI system."
    )
    chunks = [talos, education, skills, experience]

    all_sections = [
        hit(c, RetrievalMethod.HIERARCHICAL)
        for c in [skills, education, experience, talos]
    ]
    retrieval = SequenceRetrievalService([all_sections, all_sections])

    partial = AnswerContract(
        answer="The document contains Technical Skills [1].",
        citations=[Citation(source_id=1, quote="technical skills")],
        confidence="high",
        insufficient_evidence=False,
    )
    full = AnswerContract(
        answer=(
            "The document covers technical skills [1], education "
            "[2], experience [3] and the Talos system [4]."
        ),
        citations=[
            Citation(source_id=1, quote="technical skills"),
            Citation(source_id=2, quote="education"),
            Citation(source_id=3, quote="experience"),
            Citation(source_id=4, quote="talos system"),
        ],
        confidence="high",
        insufficient_evidence=False,
    )
    generation = SequenceGenerationService([partial, full])

    wf = workflow(
        retrieval,
        generation,
        AnswerRetryPlanner(router=FakeRouter(fallback="fallback-model")),
        fallback_model="fallback-model",
    )
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="What is this document about? Summarize it.",
        top_k=6,
    )

    assert outcome.succeeded is True
    assert len(outcome.attempts) == 2

    # Attempt 1: root scope, single-section answer -> coverage defect
    # -> SWITCH_MODEL (NOT narrow).
    assert outcome.attempts[0].scope.section_path_prefix == ()
    assert outcome.attempts[0].decision_action == (
        AnswerRecoveryActionType.SWITCH_MODEL.value
    )
    assert outcome.attempts[1].model == "fallback-model"

    # The recovered answer still happens at the root scope (breadth,
    # not a narrowing into one section).
    assert outcome.attempts[1].scope.section_path_prefix == ()
    assert outcome.attempts[1].decision_action == (
        AnswerRecoveryActionType.ACCEPT.value
    )
    assert outcome.answer == full


# =============================================================================
# API response surface: strategy, scope, evidence
# =============================================================================


@pytest.mark.asyncio
async def test_ask_response_exposes_retrieval_strategy_scope_and_evidence():
    from uuid import uuid4 as uuid4_factory

    from app.schemas.qa import AskResponse

    chunks = [make_chunk(("Team Alpha",), GROUNDED_TEXT)]

    retrieval = SequenceRetrievalService(
        [[hit(chunks[0], RetrievalMethod.HIERARCHICAL)]]
    )
    generation = SequenceGenerationService([grounded_answer()])
    planner = AnswerRetryPlanner(router=FakeRouter(fallback=None))

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    outcome = await wf.run(
        chunks=chunks,
        has_hierarchy=True,
        question="What is in Alpha?",
        top_k=6,
    )

    response = AskResponse.build(
        conversation_id=uuid4_factory(),
        outcome=outcome,
    )

    assert response.retrieval_method == "hierarchical"
    assert response.section_scope == "(whole document)"
    assert response.attempt_count == 1
    assert len(response.evidence) == 1
    assert response.evidence[0].snippet == GROUNDED_TEXT[:200]
    assert response.evidence[0].breadcrumb == (
        "Team Alpha"
    )
    assert len(response.citations) == 1
    assert response.citations[0].quote == "Alpha body text."

    # The response must be JSON-serializable (used by the SSE payload).
    assert isinstance(response.model_dump(mode="json"), dict)


# =============================================================================
# Streaming: per-stage events emitted in order, ending with the outcome
# =============================================================================


@pytest.mark.asyncio
async def test_stream_yields_stages_and_terminal_outcome():
    chunks = [make_chunk(("Alpha",), GROUNDED_TEXT)]

    retrieval = SequenceRetrievalService(
        [[hit(chunks[0], RetrievalMethod.HIERARCHICAL)]]
    )
    generation = SequenceGenerationService([grounded_answer()])
    planner = AnswerRetryPlanner(router=FakeRouter(fallback=None))

    wf = workflow(retrieval, generation, planner, fallback_model=None)
    events = [
        event
        async for event in wf.stream(
            chunks=chunks,
            has_hierarchy=True,
            question="What is in Alpha?",
            top_k=6,
        )
    ]

    kinds = [event["event"] for event in events]

    assert kinds == ["retrieve", "generate", "validate", "decision", "final"]

    final = events[-1]
    assert final["event"] == "final"
    assert final["succeeded"] is True
    assert isinstance(final["outcome"], QAOutcome)
    assert final["answer"] == grounded_answer().answer