"""Document processing service -- ingestion orchestration.

Bridges the persistence layer and the ingestion pipeline:

    DocumentRepository (bytes on disk of the upload)
        |
        v
    IngestionPipeline.parse  â”€â–º ParsedDocument
    IngestionPipeline.reconstruct_outline â”€â–º outline decision tree
    DocumentChunker.chunk â”€â–º chunks (breadcrumb or flat windows)
        |
        v
    Document status transitions:
        UPLOADED/READY/FAILED â”€â–º PROCESSING â”€â–º READY | FAILED

Transaction policy:

    Each status transition is its own committed transaction so a
    crash mid-processing leaves an observable state behind instead
    of a phantom "processing" row. CPU-bound stages are offloaded
    to worker threads to keep the event loop responsive.

The `process_content` core performs no I/O and is unit-testable in
isolation; `process` is the thin DB-aware wrapper.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import get_settings
from app.models.document import Document, DocumentStatus
from app.models.section import Section
from app.models.user import User
from app.providers.embeddings.client import (
    EmbeddingsClient,
    create_embeddings_client,
)
from app.repositories.document_repository import (
    DocumentRepository,
)
from app.repositories.section_repository import (
    SectionRepository,
)
from app.services.ingestion.chunk_schemas import (
    ChunkingResult,
)
from app.services.ingestion.document_chunker import (
    DocumentChunker,
)
from app.services.ingestion.exceptions import (
    IngestionError,
)
from app.services.ingestion.pdf_parser import PDFParser
from app.services.ingestion.pipeline import (
    IngestionPipeline,
)
from app.services.ingestion.schemas import (
    IngestionOutlineResult,
    ParsedDocument,
)
from app.schemas.ingestion import IngestionReportResponse

logger = logging.getLogger(
    "documentai.documents.processing"
)


class DocumentProcessingConflictError(Exception):
    """Raised when the document is already being processed."""


class DocumentProcessingFailedError(Exception):
    """Raised when ingestion failed; the document is marked FAILED.

    Carries an `IngestionReportResponse` (via `report`) with
    structured diagnostic details so callers can surface exactly why
    ingestion failed.
    """

    def __init__(
        self,
        message: str,
        *,
        report: IngestionReportResponse | None = None,
    ) -> None:
        super().__init__(message)
        self.report = report


@dataclass(slots=True)
class ProcessingOutcome:
    """Domain-level result of ingesting raw bytes."""

    parsed_document: ParsedDocument

    outline_result: IngestionOutlineResult

    chunking_result: ChunkingResult


class DocumentProcessingService:

    def __init__(
        self,
        db: AsyncSession,
        pipeline: IngestionPipeline | None = None,
        chunker: DocumentChunker | None = None,
        pdf_parser: PDFParser | None = None,
        embeddings_client: EmbeddingsClient | None = None,
    ) -> None:
        self.db = db
        self.repository = DocumentRepository(db)
        self.section_repository = SectionRepository(db)

        settings = get_settings()
        self.pipeline = pipeline or IngestionPipeline(
            pdf_parser=pdf_parser,
            enable_typography_analysis=settings.INGESTION_ENABLE_TYPOGRAPHY_ANALYSIS,
        )

        # Keep a direct reference for callers that only want parsing.
        self.pdf_parser = self.pipeline.pdf_parser

        self.chunker = chunker or DocumentChunker()

        self.embeddings_client = embeddings_client or create_embeddings_client()

    # ==================================================================
    # DB-aware orchestration
    # ==================================================================

    async def process(
        self,
        document_id: UUID,
        user: User,
    ) -> ProcessingOutcome | None:
        """Run full ingestion for an uploaded document.

        Returns:
            None when the document does not exist or belongs to
            another user.

        Raises:
            DocumentProcessingConflictError:
                If the document is already being processed.

            DocumentProcessingFailedError:
                If ingestion failed; the document has been marked
                FAILED before raising.
        """

        document = await self.repository.get_by_id_for_user(
            document_id=document_id,
            user_id=user.id,
        )

        if document is None:
            return None

        if document.status == DocumentStatus.PROCESSING:
            raise DocumentProcessingConflictError(
                "Document is already being processed."
            )

        claimed = await self.repository.claim_for_processing(
            document_id=document_id,
            user_id=user.id,
        )
        if claimed is None:
            raise DocumentProcessingConflictError(
                "Document is already being processed."
            )
        document = claimed

        content = bytes(document.file.content)

        logger.info(
            "Document processing started",
            extra={
                "document_id": str(document.id),
                "pdf_filename": document.filename,
                "size_bytes": len(content),
            },
        )

        try:
            outcome = await self.process_content(
                content=content,
                filename=document.filename,
            )

            if not outcome.chunking_result.chunks:
                raise IngestionError(
                    "Ingestion produced zero retrievable chunks. "
                    "The document cannot be marked READY."
                )

            await self._persist_sections(
                document_id=document.id,
                chunking_result=outcome.chunking_result,
            )

        except IngestionError as exc:
            await self._transition(
                document, DocumentStatus.FAILED
            )

            logger.exception(
                "Document processing failed",
                extra={
                    "document_id": str(document.id),
                    "pdf_filename": document.filename,
                    "error": str(exc),
                },
            )

            failure_report = self._build_failure_report(
                document=document,
                exc=exc,
            )

            raise DocumentProcessingFailedError(
                f"Ingestion failed: {exc}",
                report=failure_report,
            ) from exc

        except Exception as exc:
            await self._transition(
                document, DocumentStatus.FAILED
            )

            logger.exception(
                "Unexpected error during document processing",
                extra={"document_id": str(document.id)},
            )

            failure_report = self._build_failure_report(
                document=document,
                exc=exc,
            )

            raise DocumentProcessingFailedError(
                f"Ingestion failed unexpectedly: "
                f"{type(exc).__name__}: {exc}",
                report=failure_report,
            ) from exc

        await self._transition(document, DocumentStatus.READY)

        logger.info(
            "Document processing completed",
            extra={
                "document_id": str(document.id),
                "outline_source": (
                    outcome.outline_result.outline.source.value
                ),
                "succeeded": outcome.outline_result.succeeded,
                "chunk_count": len(
                    outcome.chunking_result.chunks
                ),
            },
        )

        return outcome

    # ==================================================================
    # DB-free core (unit-testable)
    # ==================================================================

    async def process_content(
        self,
        content: bytes,
        filename: str,
    ) -> ProcessingOutcome:
        """Parse, acquire the outline and chunk raw PDF bytes.

        No database access. CPU-bound stages run in worker threads.
        """

        parsed_document = await self.pdf_parser.parse(
            content=content,
            filename=filename,
        )

        outline_result = await asyncio.to_thread(
            self.pipeline.reconstruct_outline,
            parsed_document,
        )

        chunking_result = await asyncio.to_thread(
            self.chunker.chunk,
            parsed_document,
            outline_result,
        )

        return ProcessingOutcome(
            parsed_document=parsed_document,
            outline_result=outline_result,
            chunking_result=chunking_result,
        )

    # ==================================================================
    # Embedding + persistence (makes chunks retrievable)
    # ==================================================================

    def _build_failure_report(
        self,
        document: Document,
        exc: BaseException,
    ) -> IngestionReportResponse:
        """Build a structured failure report for a failed ingestion.

        Only the traceback is gated on DEBUG so non-debug logs and
        API responses stay free of internal stack frames in production.
        """
        return IngestionReportResponse.build_failure(
            document_id=document.id,
            filename=document.filename,
            exc=exc,
            include_traceback=(
                document
                and bool(get_settings().DEBUG)
            ),
        )

    async def _persist_sections(
        self,
        document_id: UUID,
        chunking_result: ChunkingResult,
    ) -> None:
        """Embed every chunk and replace the document's `Section` rows.

        Reprocessing (re-running `/documents/{id}/process`) is
        idempotent: `SectionRepository.replace_for_document` deletes
        any chunks from a previous run before inserting the new set,
        so retrieval never sees stale chunks alongside current ones.

        A single embedding request batches every chunk of the
        document; failures surface as exceptions and are handled by
        the caller's existing FAILED-transition logic, same as any
        other ingestion error.
        """

        if not chunking_result.chunks:
            await self.section_repository.replace_for_document(
                document_id, []
            )
            return

        texts = [chunk.text for chunk in chunking_result.chunks]
        embeddings = await self.embeddings_client.embed(texts)

        if len(embeddings) != len(texts):
            raise IngestionError(
                f"Embedding count mismatch: {len(embeddings)} vectors for {len(texts)} chunks."
            )

        sections = [
            Section(
                document_id=document_id,
                chunk_index=chunk.index,
                kind=chunk.kind.value,
                text=chunk.text,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section_path=list(chunk.section_path),
                heading_title=chunk.heading_title,
                heading_level=chunk.heading_level,
                embedding=embedding,
            )
            for chunk, embedding in zip(
                chunking_result.chunks, embeddings
            )
        ]

        await self.section_repository.replace_for_document(
            document_id, sections
        )

    # ==================================================================
    # Status transitions
    # ==================================================================

    async def save_ingestion_report(
        self,
        document: Document,
        report: dict,
    ) -> None:
        """Persist the observable ingestion report on the document.

        Called by the router after building the API response so the
        stored JSONB is exactly what clients saw at processing time
        -- the UI can replay ingestion decisions later without
        re-running anything.
        """

        document.ingestion_report = report

        try:
            await self.db.commit()
            await self.db.refresh(document)

        except Exception:
            await self.db.rollback()

            logger.exception(
                "Failed to persist ingestion report",
                extra={"document_id": str(document.id)},
            )

            raise

    async def _transition(
        self,
        document: Document,
        status: DocumentStatus,
    ) -> None:
        document.status = status

        try:
            await self.db.commit()
            await self.db.refresh(document)

        except Exception:
            await self.db.rollback()

            logger.exception(
                "Failed to persist document status transition",
                extra={
                    "document_id": str(document.id),
                    "status": status.value,
                },
            )

            raise
