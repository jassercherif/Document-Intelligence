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


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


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
            # An honest "I don't know" is always valid, never
            # penalized -- it is the correct output when the
            # evidence genuinely does not support an answer.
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
