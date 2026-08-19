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
    get_document_service,
)
from app.core.dependencies import CurrentUser
from app.schemas.document import (
    DocumentListResponse,
    DocumentResponse,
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
