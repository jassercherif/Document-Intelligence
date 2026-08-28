from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres.session import get_db
from app.repositories.section_repository import SectionRepository
from app.services.documents.document_processing_service import (
    DocumentProcessingService,
)
from app.services.documents.document_service import DocumentService


def get_document_service(
    db: AsyncSession = Depends(get_db),
) -> DocumentService:
    return DocumentService(db)


def get_document_processing_service(
    db: AsyncSession = Depends(get_db),
) -> DocumentProcessingService:
    return DocumentProcessingService(db)


def get_section_repository(
    db: AsyncSession = Depends(get_db),
) -> SectionRepository:
    return SectionRepository(db)
