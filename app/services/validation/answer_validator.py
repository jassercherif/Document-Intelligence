"""Grounds a generated answer in the evidence it was given.

Deliberately deterministic and LLM-free: it is the first, cheap line
of defense against the retrieval-driven hallucinations described in
"most RAG hallucinations are retrieval failures" -- if the retrieval
brick handed the model the wrong (or no) context, the citations will
not check out here, regardless of how fluent the answer reads.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from app.services.generation.prompt_rules import (
    is_whole_document_question,
)
from app.services.generation.schemas import AnswerContract
from app.services.retrieval.schemas import RetrievedChunk
from app.services.validation.schemas import (
    AnswerValidationIssue,
    AnswerValidationIssueCode,
    AnswerValidationResult,
    AnswerValidationSeverity,
)

# A quote counts as grounded if it appears verbatim, or if the
# longest common substring with the source covers at least this
# fraction of the quote (tolerates light whitespace/punctuation
# paraphrasing without accepting fabricated content).
_QUOTE_MATCH_RATIO = 0.6

_ERROR_PENALTY = 0.34
_WARNING_PENALTY = 0.1

# Whole-document answers must spread their citations across the
# evidence's sections, not stack them on the single most similar one.
# An answer that cites fewer than `_COVERAGE_MIN_FLOOR` sections, or
# fewer than one third of the document's sections (whichever is
# larger), is treated as an incomplete single-section answer. The
# 1/3-of-sections rule tolerates legitimately partial follow-ups
# ("what about his education and experience?" in a 5-section CV)
# while still rejecting "the document is one big skills section".
_COVERAGE_MIN_FLOOR = 2


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _section_key(path: tuple[str, ...], fallback: str) -> str:
    return " > ".join(path[:2]) if path else fallback


def _required_cover_target(section_count: int) -> int:
    if section_count <= _COVERAGE_MIN_FLOOR:
        return section_count

    return max(_COVERAGE_MIN_FLOOR, -(-section_count // 3))


def _quote_is_grounded(quote: str, source_text: str) -> bool:
    quote_norm = _normalize(quote)
    source_norm = _normalize(source_text)

    if not quote_norm:
        return False

    if quote_norm in source_norm:
        return True

    match = SequenceMatcher(
        None, quote_norm, source_norm
    ).find_longest_match(0, len(quote_norm), 0, len(source_norm))

    return match.size >= _QUOTE_MATCH_RATIO * len(quote_norm)


class AnswerValidator:

    def validate(
        self,
        answer: AnswerContract,
        evidence: list[RetrievedChunk],
        question: str | None = None,
        whole_document: bool = False,
    ) -> AnswerValidationResult:
        issues: list[AnswerValidationIssue] = []

        if not evidence:
            issues.append(
                AnswerValidationIssue(
                    code=(
                        AnswerValidationIssueCode
                        .NO_EVIDENCE_RETRIEVED
                    ),
                    message=(
                        "No evidence chunks were retrieved for "
                        "this question."
                    ),
                    severity=AnswerValidationSeverity.ERROR,
                )
            )

        if answer.insufficient_evidence:
            # An honest "I don't know" is a real judgment, not a
            # terminal escape hatch. It is validated -- i.e. allowed
            # to end the loop -- ONLY when the model actually saw
            # grounded sources (evidence was retrieved) and wrote an
            # articulated refusal.
            #
            # * No evidence retrieved + refusal  -> the refusal is
            #   FORCED by the prompt ("no sources"), not a judgment.
            #   Accepting it would silently hide a retrieval failure,
            #   so it must feed the retry loop (narrow/widen scope,
            #   switch strategy, switch model).
            # * Empty answer + refusal             -> generation
            #   failed (transport/parse error placeholders also land
            #   here). Retrying with a different model is the correct
            #   production response, not accepting an empty answer.
            if evidence and answer.answer.strip():
                return AnswerValidationResult(
                    is_valid=True, score=1.0, issues=issues
                )

        if not answer.answer.strip():
            issues.append(
                AnswerValidationIssue(
                    code=AnswerValidationIssueCode.EMPTY_ANSWER,
                    message=(
                        "The model returned an empty answer "
                        "without flagging insufficient evidence."
                    ),
                    severity=AnswerValidationSeverity.ERROR,
                )
            )

        if not answer.citations:
            issues.append(
                AnswerValidationIssue(
                    code=(
                        AnswerValidationIssueCode
                        .UNCITED_FACTUAL_ANSWER
                    ),
                    message=(
                        "The answer makes a claim without citing "
                        "any source."
                    ),
                    severity=AnswerValidationSeverity.ERROR,
                )
            )

        for citation in answer.citations:
            if not (1 <= citation.source_id <= len(evidence)):
                issues.append(
                    AnswerValidationIssue(
                        code=(
                            AnswerValidationIssueCode
                            .UNSUPPORTED_CITATION_INDEX
                        ),
                        message=(
                            f"Citation references source "
                            f"{citation.source_id}, which was not "
                            f"among the {len(evidence)} retrieved "
                            "sources."
                        ),
                        severity=AnswerValidationSeverity.ERROR,
                    )
                )
                continue

            source_text = evidence[citation.source_id - 1].chunk.text

            if not _quote_is_grounded(citation.quote, source_text):
                issues.append(
                    AnswerValidationIssue(
                        code=(
                            AnswerValidationIssueCode
                            .QUOTE_NOT_FOUND_IN_SOURCE
                        ),
                        message=(
                            "Citation quote for source "
                            f"{citation.source_id} could not be "
                            "matched in that source's text."
                        ),
                        severity=AnswerValidationSeverity.WARNING,
                    )
                )

        self._check_whole_document_coverage(
            answer, evidence, question, whole_document, issues
        )

        error_count = sum(
            1
            for issue in issues
            if issue.severity == AnswerValidationSeverity.ERROR
        )
        warning_count = len(issues) - error_count

        score = max(
            0.0,
            1.0
            - _ERROR_PENALTY * error_count
            - _WARNING_PENALTY * warning_count,
        )

        return AnswerValidationResult(
            is_valid=error_count == 0,
            score=round(score, 2),
            issues=issues,
        )

    @staticmethod
    def _check_whole_document_coverage(
        answer: AnswerContract,
        evidence: list[RetrievedChunk],
        question: str | None,
        whole_document: bool,
        issues: list[AnswerValidationIssue],
    ) -> None:
        """Require whole-document answers to be broad, not single-section.

        The classic failure this defends against: a document with
        sections Skills / Education / Experience where the model
        stacks every citation on the Skills chunk, so the grounded,
        "citation-valid" answer silently ignores the rest of the
        document. It is pointless only when the question itself is
        NOT a whole-document question, when the question is missing
        (validator called by tests without one), or when the document
        has fewer than two distinguishable sections.
        """
        if not whole_document or not answer.citations:
            return

        if not question or not is_whole_document_question(question):
            return

        unlabeled = "(unnamed section)"

        evidence_sections: list[str] = []
        for chunk in evidence:
            section = _section_key(chunk.chunk.section_path, unlabeled)
            if section not in evidence_sections:
                evidence_sections.append(section)

        if len(evidence_sections) < 2:
            return

        cited_sections: list[str] = []
        for citation in answer.citations:
            if not (1 <= citation.source_id <= len(evidence)):
                continue
            section = _section_key(
                evidence[citation.source_id - 1].chunk.section_path,
                unlabeled,
            )
            if section not in cited_sections:
                cited_sections.append(section)

        required = _required_cover_target(len(evidence_sections))
        covered = len(cited_sections)

        if covered >= required:
            return

        issues.append(
            AnswerValidationIssue(
                code=(
                    AnswerValidationIssueCode
                    .WHOLE_DOCUMENT_COVERAGE_MISMATCH
                ),
                message=(
                    "The question asks about the whole document but "
                    "the answer cites only "
                    f"{covered} of the {len(evidence_sections)} "
                    "sections found in the evidence "
                    f"({', '.join(evidence_sections)}); a complete "
                    "answer must cover at least "
                    f"{required} of them, not a single section."
                ),
                severity=AnswerValidationSeverity.ERROR,
            )
        )
