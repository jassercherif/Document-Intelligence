"""Domain schemas for answer validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class AnswerValidationIssueCode(StrEnum):
    EMPTY_ANSWER = "empty_answer"
    NO_EVIDENCE_RETRIEVED = "no_evidence_retrieved"
    UNCITED_FACTUAL_ANSWER = "uncited_factual_answer"
    UNSUPPORTED_CITATION_INDEX = "unsupported_citation_index"
    QUOTE_NOT_FOUND_IN_SOURCE = "quote_not_found_in_source"
    WHOLE_DOCUMENT_COVERAGE_MISMATCH = (
        "whole_document_coverage_mismatch"
    )


class AnswerValidationSeverity(StrEnum):
    WARNING = "warning"
    ERROR = "error"


@dataclass(slots=True, frozen=True)
class AnswerValidationIssue:
    code: AnswerValidationIssueCode
    message: str
    severity: AnswerValidationSeverity


@dataclass(slots=True)
class AnswerValidationResult:
    is_valid: bool
    score: float
    issues: list[AnswerValidationIssue] = field(default_factory=list)

    def issue_codes(self) -> frozenset[AnswerValidationIssueCode]:
        return frozenset(issue.code for issue in self.issues)
