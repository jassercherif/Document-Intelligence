from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)

from app.api.dependencies.document_dependencies import (
    get_document_processing_service,
    get_document_service,
    get_section_repository,
)
from app.core.dependencies import CurrentUser
from app.repositories.section_repository import SectionRepository
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
)
from app.schemas.ingestion import IngestionReportResponse
from app.schemas.structure import (
    DocumentStructureResponse,
    SectionStructureItem,
)
from app.services.documents.document_processing_service import (
    DocumentProcessingConflictError,
    DocumentProcessingFailedError,
    DocumentProcessingService,
)
from app.services.documents.document_service import (
    DocumentService,
)


router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_document(
    current_user: CurrentUser,
    file: UploadFile = File(...),
    service: DocumentService = Depends(
        get_document_service,
    ),
) -> DocumentResponse:
    """
    Upload a new document.

    The document is validated, hashed, and persisted together
    with its binary content. Document ingestion/processing is
    handled separately.
    """

    try:
        document = await service.create(
            file=file,
            user=current_user,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return document


@router.post(
    "/{document_id}/process",
    response_model=IngestionReportResponse,
    status_code=status.HTTP_200_OK,
)
async def process_document(
    document_id: UUID,
    current_user: CurrentUser,
    service: DocumentProcessingService = Depends(
        get_document_processing_service,
    ),
) -> IngestionReportResponse:
    """
    Run the ingestion pipeline on an uploaded document.

    Executes, in order:

        1. PDF parsing (typography + embedded table of contents).
        2. Outline acquisition: bookmarks when valid, else
           typography reconstruction with the recovery loop,
           else fallback.
        3. Chunking (hierarchical breadcrumbs or flat windows).

    The document status transitions PROCESSING -> READY/FAILED are
    persisted; the full observable report is returned so ingestion
    decisions can be inspected.
    """

    outcome = None

    try:
        outcome = await service.process(
            document_id=document_id,
            user=current_user,
        )

    except DocumentProcessingConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    except DocumentProcessingFailedError as exc:
        detail: str | dict = {
            "error": "ingestion_failed",
            "message": str(exc),
        }

        # Attach the structured diagnostic report when available so
        # clients can see exactly why ingestion failed.
        if exc.report is not None:
            detail["report"] = exc.report.model_dump(mode="json")

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=detail,
        ) from exc

    if outcome is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    # Reload the persisted status (READY) for the report.
    document = await service.repository.get_by_id_for_user(
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:  # pragma: no cover -- just processed above
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    report = IngestionReportResponse.build(
        document_id=document.id,
        filename=document.filename,
        status=document.status,
        parsed_page_count=outcome.parsed_document.page_count,
        parsed_has_text=outcome.parsed_document.has_text,
        parsed_has_typography=(
            outcome.parsed_document.has_typography
        ),
        parsed_has_embedded_toc=(
            outcome.parsed_document.has_existing_outline
        ),
        parsed_non_empty_page_count=(
            outcome.parsed_document.text_stats.non_empty_page_count
        ),
        parsed_empty_page_count=(
            outcome.parsed_document.text_stats.empty_page_count
        ),
        parsed_character_count=(
            outcome.parsed_document.text_stats.character_count
        ),
        parsed_word_count=(
            outcome.parsed_document.text_stats.word_count
        ),
        outline_result=outcome.outline_result,
        chunk_stats=outcome.chunking_result.stats,
        chunks=outcome.chunking_result.chunks,
    )

    # Persist the exact report the client receives, so structure and
    # ingestion decisions stay inspectable after the fact.
    await service.save_ingestion_report(
        document=document,
        report=report.model_dump(mode="json"),
    )

    return report


@router.get(
    "/{document_id}/structure",
    response_model=DocumentStructureResponse,
    status_code=status.HTTP_200_OK,
)
async def get_document_structure(
    document_id: UUID,
    current_user: CurrentUser,
    service: DocumentService = Depends(
        get_document_service,
    ),
    section_repository: SectionRepository = Depends(
        get_section_repository,
    ),
) -> DocumentStructureResponse:
    """
    Retrieve a lean projection of a processed document's chunks
    (breadcrumbs, headings, page ranges -- no text or embeddings).

    Powers the workspace's Structure view: the real stored hierarchy,
    not a re-derivation.
    """

    document = await service.get(
        document_id=document_id,
        user=current_user,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    rows = await section_repository.list_structure(document_id)

    items = [
        SectionStructureItem(
            chunk_index=row.chunk_index,
            kind=row.kind,
            heading_title=row.heading_title,
            heading_level=row.heading_level,
            breadcrumb=" > ".join(row.section_path),
            depth=len(row.section_path),
            page_start=row.page_start,
            page_end=row.page_end,
        )
        for row in rows
    ]

    return DocumentStructureResponse(
        document_id=document_id,
        section_count=len(items),
        items=items,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_documents(
    current_user: CurrentUser,
    skip: int = Query(
        default=0,
        ge=0,
        description="Number of documents to skip.",
    ),
    limit: int = Query(
        default=50,
        ge=1,
        le=100,
        description="Maximum number of documents to return.",
    ),
    service: DocumentService = Depends(
        get_document_service,
    ),
) -> DocumentListResponse:
    """
    List documents belonging to the authenticated user.
    """

    documents, total = await service.list(
        user=current_user,
        skip=skip,
        limit=limit,
    )

    return DocumentListResponse(
        items=documents,
        total=total,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
)
async def get_document(
    document_id: UUID,
    current_user: CurrentUser,
    service: DocumentService = Depends(
        get_document_service,
    ),
) -> DocumentResponse:
    """
    Retrieve a document belonging to the authenticated user.
    """

    document = await service.get(
        document_id=document_id,
        user=current_user,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return document


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_document(
    document_id: UUID,
    current_user: CurrentUser,
    service: DocumentService = Depends(
        get_document_service,
    ),
) -> None:
    """
    Delete a document belonging to the authenticated user.

    The associated DocumentFile is deleted automatically through
    the database foreign-key cascade.
    """

    deleted = await service.delete(
        document_id=document_id,
        user=current_user,
    )

    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
