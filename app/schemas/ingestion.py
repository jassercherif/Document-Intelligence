"""API response schemas for document ingestion reports.

These DTOs expose the ingestion pipeline's decisions to clients
(Swagger UI, frontend) so that structure acquisition is observable:
which branch won (embedded TOC vs typography reconstruction),
why, what the validator found, and how the document was chunked.
"""

from uuid import UUID

from pydantic import BaseModel, Field

from app.models.document import DocumentStatus
from app.services.ingestion.chunk_schemas import (
    ChunkingStats,
    DocumentChunk,
)
from app.services.ingestion.schemas import (
    DocumentOutline,
    IngestionAttempt,
    IngestionOutlineResult,
    OutlineNode,
    OutlineValidationResult,
)

# Number of leading chunks returned as previews in the report.
CHUNK_PREVIEW_LIMIT = 12

# Maximum characters of chunk text included in a preview.
CHUNK_SNIPPET_CHARS = 280


def _classify_error(exc: BaseException) -> str:
    """Map an exception to a machine-readable error code."""
    from app.services.ingestion.exceptions import (
        DocumentPageLimitExceeded,
        DocumentParsingError,
        DocumentTooLargeError,
        IngestionError,
        UnsupportedDocumentError,
    )

    if isinstance(exc, DocumentPageLimitExceeded):
        return "page_limit_exceeded"
    if isinstance(exc, DocumentTooLargeError):
        return "document_too_large"
    if isinstance(exc, UnsupportedDocumentError):
        return "unsupported_document"
    if isinstance(exc, DocumentParsingError):
        msg = str(exc).lower()
        if "empty" in msg:
            return "empty_document"
        if "not a pdf" in msg:
            return "not_a_pdf"
        if "too little" in msg or "insufficient text" in msg:
            return "no_extractable_text"
        if "too many pages" in msg:
            return "page_limit_exceeded"
        return "parsing_failed"
    if isinstance(exc, IngestionError):
        return "ingestion_error"
    return "unexpected_error"


class ValidationIssueResponse(BaseModel):

    code: str
    message: str
    severity: str
    page_number: int | None = None
    node_title: str | None = None
    level: int | None = None


class OutlineValidationResponse(BaseModel):

    is_valid: bool
    score: float
    checked_nodes: int
    max_depth: int
    duplicate_count: int
    error_count: int
    warning_count: int
    issues: list[ValidationIssueResponse]

    @classmethod
    def from_domain(
        cls,
        validation: OutlineValidationResult,
    ) -> "OutlineValidationResponse":
        return cls(
            is_valid=validation.is_valid,
            score=validation.score,
            checked_nodes=validation.checked_nodes,
            max_depth=validation.max_depth,
            duplicate_count=validation.duplicate_count,
            error_count=validation.error_count,
            warning_count=validation.warning_count,
            issues=[
                ValidationIssueResponse(
                    code=issue.code.value,
                    message=issue.message,
                    severity=issue.severity.value,
                    page_number=issue.page_number,
                    node_title=issue.node_title,
                    level=issue.level,
                )
                for issue in validation.issues
            ],
        )


class RecoveryAttemptResponse(BaseModel):
    """One recovery-loop attempt, kept for observability."""

    attempt_number: int

    action: str

    reason: str

    heading_candidate_threshold: float

    max_level: int

    validation_score: float


class OutlineNodeResponse(BaseModel):

    title: str
    level: int
    page_number: int
    confidence: float
    numbering: str | None = None
    children: list["OutlineNodeResponse"] = Field(default_factory=list)

    @classmethod
    def from_domain(
        cls,
        node: OutlineNode,
    ) -> "OutlineNodeResponse":
        return cls(
            title=node.title,
            level=node.level,
            page_number=node.page_number,
            confidence=node.confidence,
            numbering=node.numbering,
            children=[
                cls.from_domain(child)
                for child in node.children
            ],
        )


class ChunkPreviewResponse(BaseModel):

    index: int
    kind: str
    breadcrumb: str
    heading_title: str | None
    page_start: int
    page_end: int
    char_count: int
    word_count: int
    snippet: str


class ChunkingReportResponse(BaseModel):

    strategy: str
    chunk_count: int
    section_count: int
    empty_section_count: int
    oversized_split_count: int
    source_element_count: int
    source_character_count: int
    chunk_character_count: int
    character_ratio: float
    previews: list[ChunkPreviewResponse]

    @classmethod
    def from_domain(
        cls,
        stats: ChunkingStats,
        chunks: list[DocumentChunk],
    ) -> "ChunkingReportResponse":
        previews = [
            ChunkPreviewResponse(
                index=chunk.index,
                kind=chunk.kind.value,
                breadcrumb=chunk.breadcrumb,
                heading_title=chunk.heading_title,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                char_count=chunk.char_count,
                word_count=chunk.word_count,
                snippet=(
                    chunk.text[:CHUNK_SNIPPET_CHARS]
                    + ("..." if chunk.char_count > CHUNK_SNIPPET_CHARS else "")
                ),
            )
            for chunk in chunks[:CHUNK_PREVIEW_LIMIT]
        ]

        return cls(
            strategy=strategy_value(stats),
            chunk_count=stats.chunk_count,
            section_count=stats.section_count,
            empty_section_count=stats.empty_section_count,
            oversized_split_count=stats.oversized_split_count,
            source_element_count=stats.source_element_count,
            source_character_count=stats.source_character_count,
            chunk_character_count=stats.chunk_character_count,
            character_ratio=stats.character_ratio,
            previews=previews,
        )


def strategy_value(stats: ChunkingStats) -> str:
    # Kept as a tiny helper to avoid importing the enum at every call site.
    return stats.strategy.value


class IngestionErrorDetail(BaseModel):
    """Structured error information when ingestion fails."""

    error_code: str = Field(
        description="Machine-readable error code, e.g. 'parsing_failed', 'page_limit_exceeded', 'no_extractable_text'.",
    )
    error_type: str = Field(
        description="Exception class name, e.g. 'DocumentParsingError'.",
    )
    error_message: str = Field(
        description="Human-readable description of what went wrong.",
    )
    traceback: str | None = Field(
        default=None,
        description="Python traceback (only included when DEBUG=True).",
    )


class IngestionReportResponse(BaseModel):
    """Full observable outcome of ingesting one document."""

    document_id: UUID
    filename: str
    status: DocumentStatus

    # Parsed-document facts.
    page_count: int
    has_text: bool
    has_typography: bool
    has_embedded_toc: bool
    non_empty_page_count: int
    empty_page_count: int
    character_count: int
    word_count: int

    # Outline acquisition.
    succeeded: bool
    outline_source: str
    outline_confidence: float
    outline_tree: list[OutlineNodeResponse]
    validation: OutlineValidationResponse
    used_embedded_toc_branch: bool = False
    recovery_attempts: list[RecoveryAttemptResponse] = Field(default_factory=list)

    # Chunking.
    chunking: ChunkingReportResponse

    # Error details (populated only when status == FAILED).
    error: IngestionErrorDetail | None = None

    @classmethod
    def build(
        cls,
        *,
        document_id: UUID,
        filename: str,
        status: DocumentStatus,
        parsed_page_count: int,
        parsed_has_text: bool,
        parsed_has_typography: bool,
        parsed_has_embedded_toc: bool,
        parsed_non_empty_page_count: int,
        parsed_empty_page_count: int,
        parsed_character_count: int,
        parsed_word_count: int,
        outline_result: IngestionOutlineResult,
        chunk_stats: ChunkingStats,
        chunks: list[DocumentChunk],
    ) -> "IngestionReportResponse":
        outline: DocumentOutline = outline_result.outline

        attempts = [
            RecoveryAttemptResponse(
                attempt_number=attempt.attempt_number,
                action=attempt.decision.action.value,
                reason=attempt.decision.reason,
                heading_candidate_threshold=(
                    attempt.parameters.heading_candidate_threshold
                ),
                max_level=attempt.parameters.max_level,
                validation_score=attempt.validation.score,
            )
            for attempt in outline_result.attempts
        ]

        return cls(
            document_id=document_id,
            filename=filename,
            status=status,
            page_count=parsed_page_count,
            has_text=parsed_has_text,
            has_typography=parsed_has_typography,
            has_embedded_toc=parsed_has_embedded_toc,
            non_empty_page_count=parsed_non_empty_page_count,
            empty_page_count=parsed_empty_page_count,
            character_count=parsed_character_count,
            word_count=parsed_word_count,
            succeeded=outline_result.succeeded,
            outline_source=outline.source.value,
            outline_confidence=outline.confidence,
            outline_tree=[
                OutlineNodeResponse.from_domain(node)
                for node in outline.nodes
            ],
            validation=(
                OutlineValidationResponse.from_domain(
                    outline_result.validation
                )
            ),
            used_embedded_toc_branch=(
                outline_result.existing_outline_validation
                is not None
            ),
            recovery_attempts=attempts,
            chunking=ChunkingReportResponse.from_domain(
                chunk_stats,
                chunks,
            ),
        )

    @classmethod
    def build_failure(
        cls,
        *,
        document_id: UUID,
        filename: str,
        exc: BaseException,
        include_traceback: bool = False,
    ) -> "IngestionReportResponse":
        """Build a failure report with structured error details.

        Called when ingestion raises an exception; the document is
        already marked FAILED by the caller.
        """
        import traceback as _tb

        error_code = _classify_error(exc)
        error_type = type(exc).__name__
        error_message = str(exc)

        tb_text = None
        if include_traceback:
            tb_text = "".join(
                _tb.format_exception(type(exc), exc, exc.__traceback__)
            )

        return cls(
            document_id=document_id,
            filename=filename,
            status=DocumentStatus.FAILED,
            page_count=0,
            has_text=False,
            has_typography=False,
            has_embedded_toc=False,
            non_empty_page_count=0,
            empty_page_count=0,
            character_count=0,
            word_count=0,
            succeeded=False,
            outline_source="none",
            outline_confidence=0.0,
            outline_tree=[],
            validation=OutlineValidationResponse(
                is_valid=False,
                score=0.0,
                checked_nodes=0,
                max_depth=0,
                duplicate_count=0,
                error_count=1,
                warning_count=0,
                issues=[],
            ),
            chunking=ChunkingReportResponse(
                strategy="none",
                chunk_count=0,
                section_count=0,
                empty_section_count=0,
                oversized_split_count=0,
                source_element_count=0,
                source_character_count=0,
                chunk_character_count=0,
                character_ratio=0.0,
                previews=[],
            ),
            error=IngestionErrorDetail(
                error_code=error_code,
                error_type=error_type,
                error_message=error_message,
                traceback=tb_text,
            ),
        )
