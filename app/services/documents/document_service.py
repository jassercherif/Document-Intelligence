"""Document service.

Responsibilities:
    - Upload validation (MIME type, file size, duplicate detection)
    - Document CRUD
    - Transaction boundaries (commit / rollback)

Architecture:

    Router
       |
    DocumentService
       |
    +-------------------------+
    | DocumentRepository      |
    +-------------------------+
       |
    PostgreSQL
"""

import hashlib
import logging
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.settings import get_settings
from app.models.document import Document, DocumentStatus
from app.models.document_file import DocumentFile
from app.models.user import User
from app.repositories.document_repository import DocumentRepository


logger = logging.getLogger("documentai.documents")


class DocumentService:

    ALLOWED_MIME_TYPES = {"application/pdf"}

    def __init__(self, db: AsyncSession):
        self.db = db
        self.repository = DocumentRepository(db)
        self.settings = get_settings()

    async def create(
        self,
        file: UploadFile,
        user: User,
    ) -> Document:
        self._validate_filename(file)
        self._validate_mime_type(file.content_type)

        content = await file.read()
        self._validate_size(content)

        checksum = hashlib.sha256(content).hexdigest()

        existing = await self.repository.get_by_checksum(checksum)
        if existing:
            raise ValueError(
                "A document with the same content already exists."
            )

        document = Document(
            filename=file.filename,
            mime_type=file.content_type,
            checksum=checksum,
            status=DocumentStatus.UPLOADED,
            user_id=user.id,
        )
        document.file = DocumentFile(content=content)

        await self.repository.create(document)

        try:
            await self.db.commit()
            await self.db.refresh(document)
        except Exception:
            await self.db.rollback()
            logger.exception(
                "Failed to create document",
                extra={"user_id": str(user.id), "pdf_filename": file.filename},
            )
            raise

        return document

    async def get(
        self,
        document_id: UUID,
        user: User,
    ) -> Document | None:
        return await self.repository.get_by_id_for_user(
            document_id=document_id,
            user_id=user.id,
        )

    async def list(
        self,
        user: User,
        skip: int = 0,
        limit: int = 50,
    ) -> tuple[list[Document], int]:
        documents = await self.repository.list_for_user(
            user_id=user.id,
            skip=skip,
            limit=limit,
        )
        total = await self.repository.count_for_user(user_id=user.id)
        return documents, total

    async def delete(
        self,
        document_id: UUID,
        user: User,
    ) -> bool:
        document = await self.repository.get_by_id_for_user(
            document_id=document_id,
            user_id=user.id,
        )
        if document is None:
            return False

        await self.repository.delete(document)

        try:
            await self.db.commit()
        except Exception:
            await self.db.rollback()
            logger.exception(
                "Failed to delete document",
                extra={"user_id": str(user.id), "document_id": str(document_id)},
            )
            raise

        return True

    def _validate_filename(self, file: UploadFile) -> None:
        if not file.filename:
            raise ValueError("Filename is required.")

    def _validate_mime_type(self, mime_type: str | None) -> None:
        if mime_type not in self.ALLOWED_MIME_TYPES:
            raise ValueError(f"Unsupported file type: {mime_type}")

    def _validate_size(self, content: bytes) -> None:
        max_file_size = self.settings.INGESTION_MAX_FILE_SIZE

        if len(content) > max_file_size:
            raise ValueError(
                "File exceeds the maximum allowed size "
                f"({max_file_size} bytes)."
            )
