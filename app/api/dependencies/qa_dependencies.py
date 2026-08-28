from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres.session import get_db
from app.services.documents.qa_service import DocumentQAService


def get_document_qa_service(
    db: AsyncSession = Depends(get_db),
) -> DocumentQAService:
    return DocumentQAService(db)
