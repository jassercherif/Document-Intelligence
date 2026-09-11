"""Tests for the answer validator's insufficient-evidence rules.

The key contract: an "I don't know" answer is only terminal when it
is a real judgment (evidence was retrieved AND the refusal is
articulated). A refusal with empty evidence or an empty answer is a
retrieval/generation failure and must stay INVALID so the retry loop
can change something instead of silently accepting it.
"""
from app.services.generation.schemas import AnswerContract, Citation
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalMethod,
    RetrievedChunk,
)
from app.services.validation.answer_validator import AnswerValidator
from app.services.validation.schemas import (
    AnswerValidationIssueCode,
)

GROUNDED = "Alpha body text describing the hiring process."


def chunk_with(text: str = GROUNDED) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=IndexedChunk(
            id="1",
            text=text,
            section_path=("Alpha",),
            heading_title="Alpha",
            page_start=1,
            page_end=1,
            embedding=None,
        ),
        score=0.9,
        method=RetrievalMethod.HIERARCHICAL,
    )


def refusal(text: str = "The document does not mention this.") -> AnswerContract:
    return AnswerContract(
        answer=text,
        citations=[],
        confidence="low",
        insufficient_evidence=True,
    )


validator = AnswerValidator()


def test_articulated_refusal_with_evidence_is_valid():
    result = validator.validate(
        refusal(), [chunk_with()]
    )

    assert result.is_valid is True
    assert result.score == 1.0


def test_forced_refusal_without_evidence_is_invalid():
    result = validator.validate(refusal(), [])

    assert result.is_valid is False
    assert (
        AnswerValidationIssueCode.NO_EVIDENCE_RETRIEVED
        in result.issue_codes()
    )


def test_empty_refusal_with_evidence_is_invalid_generation_failure():
    result = validator.validate(refusal(""), [chunk_with()])

    assert result.is_valid is False
    assert (
        AnswerValidationIssueCode.EMPTY_ANSWER in result.issue_codes()
    )


def test_empty_refusal_without_evidence_is_invalid():
    result = validator.validate(refusal(""), [])

    assert result.is_valid is False
    assert (
        AnswerValidationIssueCode.EMPTY_ANSWER in result.issue_codes()
    )
    assert (
        AnswerValidationIssueCode.NO_EVIDENCE_RETRIEVED
        in result.issue_codes()
    )


def test_grounded_cited_answer_still_valid():
    answer = AnswerContract(
        answer="The process takes 14 days [1].",
        citations=[Citation(source_id=1, quote="takes 14 days")],
        confidence="high",
        insufficient_evidence=False,
    )

    result = validator.validate(answer, [chunk_with(
        "The hiring process takes 14 days."
    )])

    assert result.is_valid is True
    assert result.score == 1.0


def test_uncited_answer_remains_invalid():
    answer = AnswerContract(
        answer="The process takes 14 days.",
        citations=[],
        confidence="high",
        insufficient_evidence=False,
    )

    result = validator.validate(answer, [chunk_with(
        "The hiring process takes 14 days."
    )])

    assert result.is_valid is False
    assert (
        AnswerValidationIssueCode.UNCITED_FACTUAL_ANSWER
        in result.issue_codes()
    )


# =============================================================================
# Whole-document answers must not be single-section summaries
# =============================================================================


def multi_section_evidence():
    def sectioned(id: str, path: tuple[str, ...], text: str):
        return RetrievedChunk(
            chunk=IndexedChunk(
                id=id,
                text=text,
                section_path=path,
                heading_title=path[-1],
                page_start=1,
                page_end=1,
                embedding=None,
            ),
            score=0.9,
            method=RetrievalMethod.HIERARCHICAL,
        )

    return [
        sectioned("s", ("Skills",), "TECHNICAL SKILLS: Python."),
        sectioned("e", ("Education",), "EDUCATION: Master in CS."),
        sectioned(
            "x", ("Experience",), "EXPERIENCE: AI engineer."
        ),
        sectioned("t", ("Talos",), "TALOS: multi-agent AI system."),
    ]


def test_whole_document_answer_citing_one_section_is_invalid():
    evidence = multi_section_evidence()
    answer = AnswerContract(
        answer="The document is about technical skills [1].",
        citations=[Citation(source_id=1, quote="technical skills")],
        confidence="high",
        insufficient_evidence=False,
    )

    result = validator.validate(
        answer,
        evidence,
        question="What is this document about? Summarize it.",
        whole_document=True,
    )

    assert result.is_valid is False
    assert (
        AnswerValidationIssueCode.WHOLE_DOCUMENT_COVERAGE_MISMATCH
        in result.issue_codes()
    )


def test_whole_document_answer_covering_all_sections_is_valid():
    evidence = multi_section_evidence()
    answer = AnswerContract(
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

    result = validator.validate(
        answer,
        evidence,
        question="What is this document about? Summarize it.",
        whole_document=True,
    )

    assert result.is_valid is True


def test_specific_followup_may_cite_two_of_five_sections():
    evidence = [
        RetrievedChunk(
            chunk=IndexedChunk(
                id="r",
                text="JASSER CHERIF",
                section_path=("Jasser Cherif",),
                heading_title=None,
                page_start=1,
                page_end=1,
                embedding=None,
            ),
            score=0.9,
            method=RetrievalMethod.HIERARCHICAL,
        ),
        *multi_section_evidence(),
    ]
    answer = AnswerContract(
        answer="He studied computer science [2] and worked as an "
        "AI engineer [3].",
        citations=[
            Citation(source_id=2, quote="education"),
            Citation(source_id=3, quote="experience"),
        ],
        confidence="high",
        insufficient_evidence=False,
    )

    result = validator.validate(
        answer,
        evidence,
        question="What about his education and his experience?",
        whole_document=True,
    )

    assert result.is_valid is True


def test_coverage_check_off_for_scoped_questions():
    evidence = multi_section_evidence()
    answer = AnswerContract(
        answer="Python and FastAPI [1].",
        citations=[Citation(source_id=1, quote="technical skills")],
        confidence="high",
        insufficient_evidence=False,
    )

    result = validator.validate(
        answer,
        evidence,
        question="Which frameworks does the CV mention?",
        whole_document=False,
    )

    assert (
        AnswerValidationIssueCode.WHOLE_DOCUMENT_COVERAGE_MISMATCH
        not in result.issue_codes()
    )
    assert result.is_valid is True